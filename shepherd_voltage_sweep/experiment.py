"""Voltage-sweep experiment for Shepherd Nova.

    python experiment.py submit trial       # sends trial.yaml with your registered account
    python experiment.py submit full        # sends full.yaml
    python experiment.py download <id>      # after the run: fetches the result files
    python experiment.py build trial        # only if you changed nodes or firmware (Linux/WSL)

submit and download need: Python 3.11+, pip install shepherd-client
build also needs:         pip install "shepherd-core[elf]"
"""
import argparse
from pathlib import Path
from uuid import UUID

import shepherd_core.data_models as sm

HERE = Path(__file__).resolve().parent
RAMP_NODES = [2, 4, 5, 8, 10, 11, 12, 13]  # all hardware v1.3; change if nodes are offline
CONTROL_NODES = [14, 19]                   # stay at 3.3 V
RUNS = {
    # name: (energy environment, seconds) - two complete down-up cycles each
    "trial": ("synthetic_ramps_alt_3300mV_0mV_50mV_1000ms_10mA", 264),
    "full": ("synthetic_ramps_alt_3300mV_0mV_50mV_10000ms_10mA", 2640),
}


def build(kind: str) -> sm.Experiment:
    env, seconds = RUNS[kind]
    common = {
        "firmware1": sm.Firmware.from_firmware(file=HERE / "voltage_sweep_nrf52.elf", arch="nrf52"),
        "firmware2": sm.Firmware.from_firmware(file=HERE / "voltage_sweep_msp430.elf", arch="msp430"),
        "virtual_source": sm.VirtualSourceConfig(name="direct"),
        "uart_logging": sm.UartLogging(baudrate=115_200),
        "power_tracing": sm.PowerTracing(samplerate=1_000),
    }
    return sm.Experiment(
        name=f"voltage_sweep_{kind}",
        comment="On-chip temperature against supply voltage",
        duration=seconds,
        target_configs=[
            sm.TargetConfig(target_IDs=RAMP_NODES, energy_env=sm.EnergyEnvironment(name=env), **common),
            sm.TargetConfig(
                target_IDs=CONTROL_NODES,
                energy_env=sm.EnergyEnvironment(name="synthetic_static_3300mV_10mA"),
                **common,
            ),
        ],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["submit", "download", "build"])
    ap.add_argument("what", help="trial, full, or the experiment id for download")
    a = ap.parse_args()
    if a.action != "download" and a.what not in RUNS:
        raise SystemExit("Choose trial or full.")

    if a.action == "build":
        build(a.what).to_file(HERE / f"{a.what}.yaml")
        print(f"Wrote {a.what}.yaml: {len(RAMP_NODES)} ramp + {len(CONTROL_NODES)} control nodes, {RUNS[a.what][1]} s")
        return

    from shepherd_client import Client

    client = Client()  # uses the account saved by your registration
    if a.action == "submit":
        xp_id = client.create_experiment(sm.Experiment.from_file(HERE / f"{a.what}.yaml"))
        if xp_id is None or not client.schedule_experiment(xp_id):
            raise SystemExit("The testbed did not accept the experiment.")
        print("Scheduled. Keep this experiment id:", xp_id)
    else:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        if not client.download_experiment(UUID(a.what), out):
            raise SystemExit("Download incomplete. Has the experiment finished?")
        print("Saved in", out)


if __name__ == "__main__":
    main()
