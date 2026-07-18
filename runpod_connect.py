import time
import logging
import textwrap
from pathlib import Path

import paramiko
import runpod

from config import runpod_config, model_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


class RunPodSession:
    """Manages a RunPod pod lifecycle: create → SSH → execute → teardown."""

    def __init__(self):
        runpod.api_key = runpod_config.api_key
        self.pod_id: str | None = None
        self.ssh: paramiko.SSHClient | None = None
        self._poetry_path_prefix: str = ""

    # ------------------------------------------------------------------ #
    # Pod lifecycle                                                         #
    # ------------------------------------------------------------------ #

    def create_pod(self) -> str:
        log.info("Creating RunPod pod...")
        pod = runpod.create_pod(
            name=runpod_config.pod_name,
            image_name=runpod_config.image_name,
            gpu_type_id=runpod_config.gpu_type_id,
            gpu_count=runpod_config.gpu_count,
            container_disk_in_gb=runpod_config.container_disk_in_gb,
            volume_in_gb=runpod_config.volume_in_gb,
            ports="22/tcp,8000/http",
            support_public_ip=True,
            env={
                "HF_TOKEN": model_config.hf_token,
                "PYTHONUNBUFFERED": "1",
            },
        )
        self.pod_id = pod["id"]
        log.info("Pod created: %s", self.pod_id)
        return self.pod_id

    def wait_for_ready(self) -> dict:
        log.info("Waiting for pod to become ready (timeout=%ds)...", runpod_config.pod_ready_timeout)
        deadline = time.time() + runpod_config.pod_ready_timeout
        while time.time() < deadline:
            pod = runpod.get_pod(self.pod_id)
            status = pod.get("desiredStatus") or pod.get("runtime", {})
            if pod.get("runtime") and pod["runtime"].get("ports"):
                log.info("Pod is ready.")
                return pod
            log.info("  status=%s — retrying in 15s...", status)
            time.sleep(15)
        raise TimeoutError(f"Pod {self.pod_id} did not become ready in time.")

    def terminate_pod(self):
        if self.pod_id:
            runpod.terminate_pod(self.pod_id)
            log.info("Pod %s terminated.", self.pod_id)
            self.pod_id = None

    # ------------------------------------------------------------------ #
    # SSH                                                                   #
    # ------------------------------------------------------------------ #

    def _get_ssh_info(self, pod: dict) -> tuple[str, int]:
        """Extract host and SSH port from pod runtime info."""
        for port_entry in pod["runtime"]["ports"]:
            if port_entry.get("privatePort") == 22 or port_entry.get("type") == "tcp":
                host = port_entry["ip"]
                port = int(port_entry["publicPort"])
                return host, port
        raise RuntimeError("SSH port not found in pod runtime info.")

    def get_service_url(self, private_port: int = 8000) -> tuple[str, int]:
        """vLLM 서버 등 Pod 내부에서 노출한 HTTP 포트의 공인 host/port를 조회한다.
        create_pod()에서 ports="22/tcp,8000/http"로 열어둔 포트여야 한다."""
        pod = runpod.get_pod(self.pod_id)
        for entry in pod["runtime"]["ports"]:
            if entry.get("privatePort") == private_port:
                return entry["ip"], int(entry["publicPort"])
        raise RuntimeError(f"Pod {self.pod_id}에서 private port {private_port}를 찾을 수 없습니다.")

    def connect_ssh(self, pod: dict, ssh_key_path: str = "~/.ssh/id_rsa") -> paramiko.SSHClient:
        host, port = self._get_ssh_info(pod)
        log.info("Connecting via SSH to %s:%d ...", host, port)

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        key_path = Path(ssh_key_path).expanduser()
        pkey = paramiko.RSAKey.from_private_key_file(str(key_path))

        deadline = time.time() + runpod_config.ssh_timeout
        while time.time() < deadline:
            try:
                client.connect(hostname=host, port=port, username="root", pkey=pkey, timeout=30)
                log.info("SSH connection established.")
                self.ssh = client
                return client
            except Exception as exc:
                log.warning("SSH not ready yet (%s), retrying in 10s...", exc)
                time.sleep(10)

        raise TimeoutError("Could not establish SSH connection within timeout.")

    # ------------------------------------------------------------------ #
    # Remote execution                                                      #
    # ------------------------------------------------------------------ #

    def exec(self, command: str, stream_output: bool = True) -> tuple[str, str, int]:
        """Run a shell command on the remote pod."""
        if not self.ssh:
            raise RuntimeError("SSH not connected. Call connect_ssh() first.")

        _, stdout, stderr = self.ssh.exec_command(command, get_pty=True)
        out_lines, err_lines = [], []

        for line in iter(stdout.readline, ""):
            if stream_output:
                print(line, end="")
            out_lines.append(line)

        exit_code = stdout.channel.recv_exit_status()
        err_data = stderr.read().decode()
        if err_data:
            err_lines.append(err_data)

        return "".join(out_lines), "".join(err_lines), exit_code

    def exec_script(self, script: str, stream_output: bool = True) -> int:
        """Upload and run an inline Python script on the pod."""
        remote_path = "/tmp/_quant_script.py"
        sftp = self.ssh.open_sftp()
        with sftp.file(remote_path, "w") as f:
            f.write(textwrap.dedent(script))
        sftp.close()
        _, _, exit_code = self.exec(f"python {remote_path}", stream_output=stream_output)
        return exit_code

    def install_poetry(self):
        """Poetry 바이너리만 설치한다 — 의존성은 프로젝트 업로드 후 poetry_install()에서."""
        log.info("Installing Poetry on pod...")
        _, err, code = self.exec(
            "curl -sSL https://install.python-poetry.org | python3 -", stream_output=False
        )
        if code != 0:
            raise RuntimeError(f"Poetry 설치 실패: {err}")
        # 이후 exec()마다 PATH에 poetry가 잡히도록 매 명령 앞에 export를 붙인다(비대화형 셸은 .bashrc 미로드).
        self._poetry_path_prefix = 'export PATH="$HOME/.local/bin:$PATH"; '

    def poetry_install(self, project_dir: str = "/root/quantization_project"):
        """gptqmodel은 torch가 이미 설치된 뒤 --no-build-isolation으로 설치해야 해서
        `poetry install`과 별도 스텝으로 분리한다 (SETUP.md "빠른 시작"의 로컬 설치 절차와 동일).

        Docker 이미지를 빌드/푸시하는 대신, 업로드된 pyproject.toml/poetry.lock으로 그 자리에서
        가상환경을 만든다 — RunPod 워커 하나 띄우는 데 이미지 빌드-푸시-풀을 거칠 필요가 없어 가볍다.
        """
        log.info("Running `poetry install` on pod (this replaces the old per-package pip installs)...")
        prefix = self._poetry_path_prefix
        cmd = (
            f"{prefix}cd {project_dir} && poetry install --no-root --without gptq "
            "&& printf 'torch==2.6.0\\ntorchvision==0.21.0\\ntransformers==4.51.3\\n' > /tmp/constraints.txt "
            "&& poetry run pip install --no-build-isolation -c /tmp/constraints.txt "
            "'gptqmodel>=2.0.0,<3.0.0'"
        )
        _, _, code = self.exec(cmd)
        if code != 0:
            raise RuntimeError("poetry install 실패 — 위 로그를 확인하세요.")

    def poetry_pip_install(self, extra_pip: str, project_dir: str = "/root/quantization_project"):
        """poetry.lock을 건드리지 않고 이번 세션에서만 추가/상향 설치가 필요할 때 사용.
        예: gpt-oss 서빙에 필요한 최신 vllm/transformers를 lock 변경 없이 임시로 설치."""
        if not extra_pip.strip():
            return
        log.info("Installing extra packages for this session: %s", extra_pip)
        prefix = self._poetry_path_prefix
        _, _, code = self.exec(f"{prefix}cd {project_dir} && poetry run pip install -U {extra_pip}")
        if code != 0:
            raise RuntimeError(f"추가 패키지 설치 실패: {extra_pip}")

    # ------------------------------------------------------------------ #
    # Context manager                                                       #
    # ------------------------------------------------------------------ #

    def __enter__(self):
        """Pod 생성 + SSH 연결까지만 수행한다. 의존성 설치는 프로젝트 업로드 후
        poetry_install()을 별도로 호출해야 한다(순서상 pyproject.toml이 먼저 올라가 있어야 함)."""
        self.create_pod()
        pod = self.wait_for_ready()
        self.connect_ssh(pod)
        return self

    def __exit__(self, *_):
        if self.ssh:
            self.ssh.close()
        self.terminate_pod()
