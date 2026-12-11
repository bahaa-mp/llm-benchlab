"""Fail-closed preflight and bounded SSM control plane. No SSH or account bootstrap."""

import datetime as dt
import hashlib
import io
import json
import shlex
import ssl
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from .core import ROOT, budget, schedule, server_args, write
from .data import natural
from .infra import synth


def session(c, profile):
    return boto3.Session(
        profile_name=profile or None, region_name=c["hardware"]["region"]
    )


def public_checks(c):
    m = c["model"]
    ctx = ssl.create_default_context(
        cafile="/etc/ssl/cert.pem"
        if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").exists()
        else None
    )

    def get(url, **kw):
        return urllib.request.urlopen(
            urllib.request.Request(url, **kw), timeout=20, context=ctx
        )

    hf = "https://huggingface.co/"
    info = json.load(get(hf + "api/models/" + m["id"] + "/revision/" + m["revision"]))
    if info.get("sha") != m["revision"] or info.get("gated"):
        raise ValueError("Unavailable public checkpoint")
    names = [
        s["rfilename"]
        for s in info["siblings"]
        if s["rfilename"].endswith(".safetensors")
    ]
    if not names:
        raise ValueError("Missing model weights")
    with get(
        hf + m["id"] + "/resolve/" + m["revision"] + "/" + names[0],
        headers={"Range": "bytes=0-0"},
    ) as f:
        if not f.read(1):
            raise ValueError("Cannot read model shard")
    model_cfg = json.load(
        get(hf + m["id"] + "/resolve/" + m["revision"] + "/config.json")
    )
    if (
        model_cfg.get("text_config", model_cfg).get(
            "max_position_embeddings", m["context"]
        )
        < m["context"]
    ):
        raise ValueError("Context exceeds checkpoint")
    name, digest = m["image"].split("@")
    token = json.load(
        get(
            "https://auth.docker.io/token?service=registry.docker.io&scope=repository:"
            + name
            + ":pull"
        )
    )["token"]
    accept = "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json"
    with get(
        f"https://registry-1.docker.io/v2/{name}/manifests/{digest}",
        headers={"Authorization": "Bearer " + token, "Accept": accept},
    ) as f:
        if f.headers.get("Docker-Content-Digest") != digest:
            raise ValueError("Image digest mismatch")
        index = json.load(f)
        if index.get("manifests") and not any(
            x.get("platform", {}).get("architecture") == "amd64"
            for x in index["manifests"]
        ):
            raise ValueError("No amd64 image")
    return {"revision": info["sha"], "shards": len(names), "digest": digest}


def price(api, region, sku):
    params = {
        "regionCode": region,
        "instanceType": sku,
        "operatingSystem": "Linux",
        "preInstalledSw": "NA",
        "tenancy": "Shared",
        "capacitystatus": "Used",
    }
    resp = api.get_products(
        ServiceCode="AmazonEC2",
        Filters=[
            {"Type": "TERM_MATCH", "Field": k, "Value": v} for k, v in params.items()
        ],
    )
    rates = {
        float(dim["pricePerUnit"]["USD"])
        for x in resp["PriceList"]
        for t in json.loads(x)["terms"]["OnDemand"].values()
        for dim in t["priceDimensions"].values()
        if dim["unit"] == "Hrs"
    }
    if len(rates) != 1 or min(rates) <= 0:
        raise RuntimeError(f"Ambiguous or missing price for {sku}")
    return rates.pop()


def aws_checks(c, s):
    h = c["hardware"]
    reg = h["region"]
    account = s.client("sts").get_caller_identity()["Account"]
    if c.get("expected_account") and account != c["expected_account"]:
        raise ValueError("AWS caller account does not match --expected-account")
    print(f"AWS account ending {account[-4:]} · {reg}")
    ec = s.client("ec2")
    pricing = s.client("pricing", region_name="us-east-1")
    sm = s.client("ssm")
    quotas = s.client("service-quotas")
    types = [h["server"], h["client"]]
    specs = {
        x["InstanceType"]: x
        for x in ec.describe_instance_types(InstanceTypes=types)["InstanceTypes"]
    }
    g = specs[h["server"]]
    if (
        sum(x["Count"] for x in g["GpuInfo"]["Gpus"]) != h["gpu_count"]
        or g["GpuInfo"]["TotalGpuMemoryInMiB"] < h["memory_gb"] * 950
        or not g.get("InstanceStorageSupported")
    ):
        raise ValueError("GPU count, memory or NVMe mismatch")
    usage = {"server": 0, "client": 0}
    existing = [
        i
        for p in ec.get_paginator("describe_instances").paginate(
            Filters=[{"Name": "instance-state-name", "Values": ["pending", "running"]}]
        )
        for res in p["Reservations"]
        for i in res["Instances"]
        if not i.get("InstanceLifecycle")
    ]
    for i in existing:
        family = i["InstanceType"].split(".")[0]
        key = (
            "server"
            if family.startswith(("g", "vt"))
            else "client"
            if family[0] in "acdhimrtz" and not family.startswith(("hpc", "inf", "trn"))
            else None
        )
        if key:
            usage[key] += (
                i["CpuOptions"]["CoreCount"] * i["CpuOptions"]["ThreadsPerCore"]
            )
    result = {"quota": {}, "observed_used_vcpus": usage, "prices": {}}
    azs = []
    names = {
        "server": "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id",
        "client": "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id",
    }
    for key, code in [
        ("server", h.get("quota_code", "L-DB2E81BA")),
        ("client", "L-1216C47A"),
    ]:
        sku = h[key]
        need = specs[sku]["VCpuInfo"]["DefaultVCpus"]
        q = quotas.get_service_quota(ServiceCode="ec2", QuotaCode=code)["Quota"][
            "Value"
        ]
        result["quota"][key] = q
        if q - usage[key] < need:
            raise ValueError(
                f"{reg} {code}: {q} vCPUs with {usage[key]} observed used, need {need} more"
            )
        result["prices"][key] = price(pricing, reg, sku)
        azs.append(
            {
                x["Location"]
                for x in ec.describe_instance_type_offerings(
                    LocationType="availability-zone",
                    Filters=[{"Name": "instance-type", "Values": [sku]}],
                )["InstanceTypeOfferings"]
            }
        )
        ami = sm.get_parameter(Name=names[key])["Parameter"]["Value"]
        image = ec.describe_images(ImageIds=[ami])["Images"][0]
        result[key] = ami
        result[key + "_root"] = image["RootDeviceName"]
        result[key + "_size"] = next(
            d["Ebs"]["VolumeSize"]
            for d in image["BlockDeviceMappings"]
            if d["DeviceName"] == image["RootDeviceName"]
        )
    common = sorted(set.intersection(*azs))
    if not common:
        raise RuntimeError("No common AZ")
    result["offered_zones"] = common
    result["az"] = c.get("az") or common[0]
    if result["az"] not in common:
        raise ValueError(
            f"Requested AZ is unavailable for the instance pair. Offerings: {common}"
        )
    result["checked_at"] = time.time()
    try:
        result["spot_snapshot"] = [
            {k: i[k] for k in ("InstanceType", "SpotPrice")}
            for i in ec.describe_spot_price_history(
                InstanceTypes=types,
                StartTime=dt.datetime.now(dt.UTC),
                ProductDescriptions=["Linux/UNIX"],
                AvailabilityZone=result["az"],
            )["SpotPriceHistory"]
        ]
    except ClientError:
        result["spot_snapshot"] = None
    h["prices"] = result["prices"]
    budget(c)
    return result


def preflight(c, profile):
    c["dataset"] = natural(c)
    print("Text source:", c["dataset"]["source"], flush=True)
    errors = []
    s = None
    try:
        c["public"] = public_checks(c)
        print("Verified model, context, first weight shard and Docker digest")
    except Exception as e:  # noqa: BLE001 - aggregate independent provider failures
        errors.append("Model/image: " + str(e).split("?")[0][:220])
    try:
        s = session(c, profile)
        c["aws"] = aws_checks(c, s)
        print("Live AWS checks", json.dumps(c["aws"]))
    except Exception as e:  # noqa: BLE001 - aggregate independent provider failures
        errors.append("AWS: " + str(e)[:400])
    if errors:
        raise RuntimeError("\n".join(errors))
    return s


def bundle(c):
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as a:
        for p in (ROOT / "benchlab").glob("*.py"):
            a.write(p, "benchlab/" + p.name)
        a.writestr("config.json", json.dumps(c))
    return z.getvalue()


def bootstrap(c, role):
    engine = c["engine"]
    packages = "aiperf==0.14.0" if engine == "aiperf" else "guidellm==0.8.1 tiktoken"
    return (
        f"""set -eu
cloud-init status --wait >/dev/null || test $? = 2
export DEBIAN_FRONTEND=noninteractive
mkdir -p /opt/bench
cd /opt/bench
if ! python3 -m venv env > venv.log 2>&1; then
  # Ubuntu patch associations can own the lists / dpkg locks during first boot.
  install_venv() {{
    apt-get -o Acquire::Retries=2 -o DPkg::Lock::Timeout=90 update -qq &&
    apt-get -o DPkg::Lock::Timeout=90 install -y -qq python3-venv
  }}
  n=0
  until install_venv > install-apt.log 2>&1; do
    n=$((n+1))
    if [ "$n" -ge 24 ] || ! grep -Eqi 'lock|temporarily unavailable' install-apt.log; then tail -20 install-apt.log; exit 1; fi
    sleep 5
  done
  python3 -m venv env
fi
env/bin/pip install -q boto3 psutil prometheus-client nvidia-ml-py huggingface-hub {packages} > install-pip.log 2>&1 || (tail install-pip.log; exit 1)
env/bin/python -c "import boto3,zipfile; boto3.client('s3',region_name='{c["hardware"]["region"]}').download_file('{c["bucket"]}','{c["rid"]}/bundle.zip','bundle.zip'); zipfile.ZipFile('bundle.zip').extractall('.')"
echo {role} > role
"""
        + (NVME if role == "server" else "")
        + """
env/bin/python -m benchlab.worker prepare > prepare.log 2>&1 || (tail -15 prepare.log; exit 1)
"""
        + (
            "systemd-run --unit=bench-telemetry --working-directory=/opt/bench /opt/bench/env/bin/python -m benchlab.worker telemetry"
            if role == "server"
            else ""
        )
    )


NVME = r"""dev=$(lsblk -dnpo NAME,MODEL | awk '/Amazon EC2 NVMe Instance Storage/{print $1;exit}')
test -b "$dev" || { echo 'No ephemeral NVMe device'; exit 1; }
mnt=$(lsblk -nro MOUNTPOINT "$dev" | awk '/^\//{print; exit}')
if [ -z "$mnt" ]; then
  if ! blkid "$dev" >/dev/null; then
    test "$(lsblk -nro TYPE "$dev" | wc -l)" -eq 1
    mkfs.ext4 -q "$dev"
  fi
  mkdir -p /bench-nvme
  mount "$dev" /bench-nvme
else
  test "$mnt" != /
  mkdir -p "$mnt/bench"
  test -e /bench-nvme || ln -s "$mnt/bench" /bench-nvme
fi
mkdir -p /bench-nvme/cache /bench-nvme/model
# Keep image layers and extract space on instance storage. This instance is
# owned by this run. Preserve the AMI's existing files beneath the bind mounts.
if ! mountpoint -q /var/lib/docker && [ ! -e /bench-nvme/image-store.ready ]; then
  test -z "$(docker ps -aq)" || { echo 'Unexpected pre-existing containers'; exit 1; }
  systemctl stop docker.socket docker.service containerd.service
  for dir in docker containerd; do
    mkdir -p "/bench-nvme/image-$dir" "/var/lib/$dir"
    mount --bind "/bench-nvme/image-$dir" "/var/lib/$dir"
  done
  systemctl start containerd.service docker.service
  docker info >/dev/null
  touch /bench-nvme/image-store.ready
fi
nvidia-smi -L
"""


class ExtendAtCheckpoint(Exception):
    """The user requested additional time and the current window completed."""


class Remote:
    def __init__(self, c, s, folder):
        self.c = c
        self.s = s
        self.folder = folder
        self.ssm = s.client("ssm", config=Config(retries={"max_attempts": 3}))
        self.s3 = s.client("s3")
        self.cf = s.client("cloudformation")
        self.label = None
        self.winner = "A"

    def save(self, rows):
        write(self.folder / "points.json", rows)
        self.s3.upload_file(
            str(self.folder / "points.json"),
            self.c["bucket"],
            self.c["rid"] + "/points.json",
        )

        if (
            self.label == "B"
            and not self.c.get("extension")
            and (self.folder / "extension-request.json").is_file()
        ):
            raise ExtendAtCheckpoint()

    def extend_at_checkpoint(self):
        from .extension import (
            checkpoint_rows,
            continue_b,
            extend_budget,
            extend_watchdogs,
        )

        c = self.c
        req = json.loads((self.folder / "extension-request.json").read_text())
        if req["rid"] != c["rid"]:
            raise ValueError("Extension request belongs to a different run")
        hard = extend_budget(c, req["hours"], req["budget_usd"])
        rows = checkpoint_rows(self)
        proof = extend_watchdogs(self, hard)
        proof.update(
            instance_ids=[self.outputs["ServerId"], self.outputs["ClientId"]],
            checkpoint_windows=len(rows),
        )
        c["extension"]["proof"] = proof
        write(self.folder / "extension-proof.json", proof)
        public = {
            **c,
            "dataset": {k: v for k, v in c["dataset"].items() if k != "prompts"},
        }
        write(self.folder / "manifest.json", public)
        for name in ("manifest.json", "extension-proof.json"):
            self.s3.upload_file(
                str(self.folder / name), c["bucket"], c["rid"] + "/" + name
            )
        for obj in self.s3.list_objects_v2(
            Bucket=c["bucket"], Prefix=c["rid"] + "/server/A/"
        ).get("Contents", []):
            k = obj["Key"]
            self.s3.copy_object(
                Bucket=c["bucket"],
                CopySource={"Bucket": c["bucket"], "Key": k},
                Key=k.replace("/server/A/", "/server/original-A/", 1),
            )
        print(
            "Extended on the same instances. Verified watchdog:",
            proof["new_schedule"],
            flush=True,
        )
        return continue_b(c, self, rows)

    def ssm_run(self, role, cmd):
        id_ = self.outputs[role.title() + "Id"]
        limit = int(self.c["deadline"] - time.time())
        if limit < 5:
            raise TimeoutError("Budget deadline reached")
        run = self.ssm.send_command(
            InstanceIds=[id_],
            DocumentName="AWS-RunShellScript",
            Parameters={"commands": [cmd], "executionTimeout": [str(max(30, limit))]},
        )["Command"]["CommandId"]
        while time.time() < self.c["deadline"]:
            time.sleep(2)
            try:
                r = self.ssm.get_command_invocation(CommandId=run, InstanceId=id_)
            except self.ssm.exceptions.InvocationDoesNotExist:
                continue
            if r["Status"] == "Success":
                return r["StandardOutputContent"]
            if r["Status"] not in ("Pending", "InProgress", "Delayed"):
                raise RuntimeError(
                    role
                    + " "
                    + r["Status"]
                    + " "
                    + r["StandardErrorContent"][-950:]
                    + " "
                    + r["StandardOutputContent"][-650:]
                )
        raise TimeoutError("SSM time budget expired")

    def command(self, role, *args):
        return self.ssm_run(
            role,
            "set -eu\ncd /opt/bench\nexport PATH=/opt/bench/env/bin:$PATH\n"
            + shlex.join(["env/bin/python", "-m", "benchlab.worker", *args]),
        )

    def start(self, label, best):
        if self.label:
            self.command("server", "capture", self.label)
        print("Starting", label, "scheduler", best, flush=True)
        self.command(
            "server", "start", label, json.dumps(server_args(self.c, label, best))
        )
        self.label = label
        if label == "C":
            self.winner = best
            self.c["mtp_base"] = best
            write(self.folder / "mtp-base.json", {"config": best})
            self.s3.upload_file(
                str(self.folder / "mtp-base.json"),
                self.c["bucket"],
                self.c["rid"] + "/mtp-base.json",
            )

    def point(self, j):
        local = j["placement"] == "local"
        url = "http://" + ("127.0.0.1" if local else self.outputs["Address"]) + ":8000"
        print(j, flush=True)
        result = json.loads(
            self.command("server" if local else "client", "point", json.dumps(j), url)
            .strip()
            .splitlines()[-1]
        )
        if result["n"] == 0:
            raise RuntimeError("Invalid or empty point: " + str(result["flags"]))
        result["winner"] = self.winner
        return result

    def ready(self):
        while time.time() < min(self.c["deadline"], self.c["started"] + 900):
            s = self.cf.describe_stacks(StackName=self.stack)["Stacks"][0]
            if s["StackStatus"] == "CREATE_COMPLETE":
                self.outputs = {o["OutputKey"]: o["OutputValue"] for o in s["Outputs"]}
                ids = [self.outputs[x] for x in ["ClientId", "ServerId"]]
                instances = self.ssm.describe_instance_information(
                    Filters=[{"Key": "InstanceIds", "Values": ids}]
                )["InstanceInformationList"]
                if len([x for x in instances if x["PingStatus"] == "Online"]) == 2:
                    return
            elif s["StackStatus"] != "CREATE_IN_PROGRESS":
                reasons = []
                try:
                    for event in self.cf.describe_stack_events(StackName=self.stack)[
                        "StackEvents"
                    ]:
                        if event["ResourceStatus"] == "CREATE_FAILED":
                            reasons.append(
                                f"{event['LogicalResourceId']}: {event.get('ResourceStatusReason', '')[:700]}"
                            )
                except ClientError:
                    pass
                raise RuntimeError(
                    " | ".join(reasons)
                    or s.get("StackStatusReason")
                    or s["StackStatus"]
                )
            time.sleep(6)
        raise TimeoutError("Instances not ready within bootstrap allowance")

    def cleanup(self):
        # Terminate only resources of this run, even if the stack is still creating.
        try:
            ec = self.s.client("ec2")
            rs = ec.describe_instances(
                Filters=[
                    {"Name": "tag:BenchmarkRun", "Values": [self.c["rid"]]},
                    {
                        "Name": "instance-state-name",
                        "Values": ["running", "pending", "stopping", "stopped"],
                    },
                ]
            )["Reservations"]
            ids = [i["InstanceId"] for r in rs for i in r["Instances"]]
            if ids:
                ec.terminate_instances(InstanceIds=ids)
        finally:
            self.cf.delete_stack(StackName=self.stack)
            self.cf.get_waiter("stack_delete_complete").wait(
                StackName=self.stack, WaiterConfig={"Delay": 8, "MaxAttempts": 60}
            )

    def collect(self, include_raw=False):
        bucket = self.c.get("bucket")
        if not bucket:
            return
        prefix = self.c["rid"] + "/"
        root = (self.folder / "artifacts").resolve()

        def fetch(obj):
            key = obj["Key"]
            relative = key.removeprefix(prefix)
            if (
                key.endswith("/")
                or relative == "bundle.zip"
                or (not include_raw and relative.endswith("raw.jsonl.gz"))
            ):
                return
            path = (root / relative).resolve()
            if not key.startswith(prefix) or not path.is_relative_to(root):
                raise ValueError("Invalid artifact name")
            # A matching single-part ETag can verify an already fetched file.
            # Multipart or opaque ETags fall back to the normal S3 download.
            etag = obj.get("ETag", "").strip('"')
            if (
                len(etag) == 32
                and path.is_file()
                and path.stat().st_size == obj["Size"]
            ):
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "md5").hexdigest() == etag:
                        return
            path.parent.mkdir(exist_ok=True, parents=True)
            self.s3.download_file(bucket, key, str(path))

        with ThreadPoolExecutor(max_workers=8) as pool:
            for page in self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=prefix
            ):
                list(pool.map(fetch, page.get("Contents", [])))

    def execute(self):
        c = self.c
        limits = budget(c)
        c["started"] = time.time()
        origin = c.setdefault("budget_started", c["started"])
        c["deadline"] = origin + limits["stop_work_seconds"]
        if c["deadline"] - c["started"] < 900:
            raise ValueError(
                "Less than 15 minutes left on the original experiment clock"
            )
        template = synth(c, c["rid"], c["aws"], origin + limits["terminate_seconds"])
        write(self.folder / "template.json", template)
        self.stack = c["rid"]
        self.cf.create_stack(
            StackName=self.stack,
            TemplateBody=json.dumps(template),
            Capabilities=["CAPABILITY_IAM"],
            TimeoutInMinutes=15,
            OnFailure="DELETE",
        )
        try:
            self.ready()
            c["bucket"] = self.outputs["Bucket"]
            public = {
                **c,
                "dataset": {k: v for k, v in c["dataset"].items() if k != "prompts"},
            }
            write(self.folder / "manifest.json", public)
            self.s3.put_object(
                Bucket=c["bucket"],
                Key=c["rid"] + "/manifest.json",
                Body=json.dumps(public).encode(),
            )
            self.s3.put_object(
                Bucket=c["bucket"], Key=c["rid"] + "/bundle.zip", Body=bundle(c)
            )
            with ThreadPoolExecutor(2) as pool:
                futures = [
                    pool.submit(self.ssm_run, r, bootstrap(c, r))
                    for r in ["server", "client"]
                ]
                for f in futures:
                    f.result()
            try:
                c["schedule"] = schedule(c, self, c["deadline"])
            except ExtendAtCheckpoint:
                c["schedule"] = self.extend_at_checkpoint()
            if time.time() + 5 < c["deadline"]:
                self.command("server", "capture", self.label)
        finally:
            try:
                self.cleanup()
                c["cleanup"] = "stack deletion verified"
            finally:
                c["ended"] = time.time()
                self.collect()
