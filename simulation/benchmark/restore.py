"""Restore the archived qpos arrays for audit.py, state.py and cinema.py."""

import csv
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / "episodes.csv").open() as stream:
    expected = {"paths/" + row["uid"] + ".npy" for row in csv.DictReader(stream)}
if len(expected) != 8088 or any(
    Path(name).parent != Path("paths") for name in expected
):
    raise ValueError("Unexpected episode index")
(root / "paths").mkdir(exist_ok=True)
for archive in sorted((root / "trajectories").glob("*.tar.xz")):
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or member.name not in expected:
                raise ValueError(member.name)
            expected.remove(member.name)
            target = root / member.name
            data = tar.extractfile(member).read()
            if target.exists():
                if target.read_bytes() != data:
                    raise FileExistsError(
                        f"Different trajectory already exists: {target}"
                    )
            else:
                target.write_bytes(data)
if expected:
    raise ValueError(f"Missing {len(expected)} trajectories")
print("Restored 8088 trajectories")
