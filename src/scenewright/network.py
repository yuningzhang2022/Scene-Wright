"""Docker networks for isolated runs:
  - Per-run internal network joining only that run's containers (no external route).
  - Shared `sw-egress` network used exclusively by each run's egress allow-list proxy.

    python -m scenewright network [ensure | status | remove]

When run as root, `ensure` also installs iptables rules blocking private RFC1918/link-local
ranges and host INPUT from `sw-egress`. Without root, those rules are skipped and `run.json`
records `egress_lan_blocked: false`.
"""

import fcntl
import ipaddress
import json
import subprocess
import sys

from scenewright import config

NETWORK = "sw-egress"
SUBNET = "172.31.254.0/24"
PRIVATE = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16")
RULES = [("DOCKER-USER", ["-s", SUBNET, "-d", net, "-j", "DROP"]) for net in PRIVATE]
RULES.append(("INPUT", ["-s", SUBNET, "-j", "DROP"]))  # a host itself
RUN_SUBNETS = ipaddress.ip_network("10.231.0.0/16")  # each run's internal network gets a /24 of it
IPTABLES = ["iptables", "-w", "30"]  # wait for the xtables lock: runs that start together all call ensure()


def has_rule(chain, rule):
    return subprocess.run([*IPTABLES, "-C", chain, *rule], capture_output=True).returncode == 0


def has_network():
    return subprocess.run(["docker", "network", "inspect", NETWORK], capture_output=True).returncode == 0


def ensure() -> bool:
    """sw-egress and its rules; whether the LAN is blocked (False without root: no rules)."""
    if not has_network():
        done = subprocess.run(
            ["docker", "network", "create", "--subnet", SUBNET, "--label", config.LABEL,
             "-o", "com.docker.network.bridge.enable_icc=false", NETWORK],
            capture_output=True, text=True,
        )  # fmt: skip
        if done.returncode != 0 and "already exists" not in done.stderr:  # another run made it meanwhile
            raise SystemExit(f"cannot create {NETWORK}: {done.stderr.strip()}")
    if not config.ROOT_USER:
        print(f"scenewright: not root, so no iptables rules: {NETWORK} reaches the LAN and this machine", file=sys.stderr)
        return False
    for chain, rule in RULES:
        if not has_rule(chain, rule):
            subprocess.run([*IPTABLES, "-I", chain, "1", *rule], check=True)
    return True


def used_subnets() -> set:
    ids = subprocess.run(["docker", "network", "ls", "-q"], capture_output=True, text=True, check=True).stdout.split()
    out = subprocess.run(["docker", "network", "inspect", *ids], capture_output=True, text=True, check=True).stdout
    return {ipaddress.ip_network(c["Subnet"]) for n in json.loads(out) for c in (n["IPAM"]["Config"] or []) if "Subnet" in c}


def create_internal(name: str) -> str:
    """A run's internal network, on a /24 of RUN_SUBNETS that no network uses. Docker's default pools
    hold about 30 networks in all, too few for many runs at once (and they are everyone's), so runs
    take their own; a lock keeps runs that start together from taking the same one."""
    with (config.STATE / "network.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = used_subnets()
        subnet = next((s for s in RUN_SUBNETS.subnets(new_prefix=24) if not any(s.overlaps(u) for u in used)), None)
        if subnet is None:
            raise SystemExit(f"no free /24 left in {RUN_SUBNETS}")
        subprocess.run(["docker", "network", "create", "--internal", "--subnet", str(subnet), "--label", config.LABEL,
                        "-o", "com.docker.network.bridge.inhibit_ipv4=true", name],  # no host address: no way off it
                       check=True, capture_output=True)  # fmt: skip
    return name


def remove_internal(name: str) -> None:
    subprocess.run(["docker", "network", "rm", name], capture_output=True)


def remove():
    for chain, rule in RULES if config.ROOT_USER else []:
        while has_rule(chain, rule):
            subprocess.run([*IPTABLES, "-D", chain, *rule], check=True)
    if has_network():
        subprocess.run(["docker", "network", "rm", NETWORK], check=True, capture_output=True)


def status():
    print(f"{NETWORK} ({SUBNET}): {'present' if has_network() else 'missing'}")
    if not config.ROOT_USER:
        print("  rules: not checked (iptables needs root); the LAN is NOT blocked")
        return
    for chain, rule in RULES:
        print(f"  {'ok     ' if has_rule(chain, rule) else 'MISSING'} {chain} {' '.join(rule)}")


def main(argv=None) -> None:
    action = (argv or ["status"])[0]
    if action not in ("ensure", "status", "remove"):
        raise SystemExit("usage: scenewright network ensure|status|remove")
    {"ensure": ensure, "status": status, "remove": remove}[action]()
    if action != "status":
        status()
