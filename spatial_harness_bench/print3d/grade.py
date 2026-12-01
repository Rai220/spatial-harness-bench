"""Render one untrusted OpenSCAD file and compare the two closed solids in mm³."""
from pathlib import Path
import os
import shutil
import stat
import struct
import subprocess
from tempfile import TemporaryDirectory

import manifold3d as mf
import numpy as np


MAX_SOURCE = 512 * 1024
MAX_TRIANGLES = 250_000
# A translated, binary-exact 2 mm³ slab can sum to 2.000000000000284 mm³.
VOLUME_ROUNDOFF_MM3 = 1e-12


class InvalidModel(ValueError):
    pass


def read_source(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except (FileNotFoundError, IsADirectoryError, PermissionError) as exc:
        raise InvalidModel("missing or unreadable model.scad") from exc
    except OSError as exc:
        if Path(path).is_symlink():
            raise InvalidModel("model.scad must be a regular file") from exc
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_SOURCE:
            raise InvalidModel("model.scad must be a regular file of at most 512 KiB")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            content = stream.read(MAX_SOURCE + 1)
        if not content or len(content) > MAX_SOURCE:
            raise InvalidModel("empty or oversized model.scad")
        return content
    finally:
        os.close(fd)


def render(source, output):
    with TemporaryDirectory(prefix="print3d-render-") as tmp:
        root = Path(tmp)
        (root / "model.scad").write_bytes(source)
        (root / "out").mkdir()
        binary = shutil.which("openscad", path="/usr/bin:/bin")
        if not binary or not shutil.which("bwrap") or not shutil.which("prlimit"):
            raise RuntimeError("Install openscad, bubblewrap and util-linux on the evaluation host")
        cmd = ["prlimit", "--cpu=55", "--as=2147483648", "--fsize=16000000", "--nofile=128",
               "--", "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
               "--clearenv", "--ro-bind", "/usr", "/usr"]
        for directory in ("bin", "lib", "lib64"):
            path = Path("/") / directory
            if path.is_symlink():
                cmd += ["--symlink", os.readlink(path), str(path)]
            elif path.is_dir():
                cmd += ["--ro-bind", str(path), str(path)]
        cmd += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--dir", "/input",
                "--ro-bind", str(root / "model.scad"), "/input/model.scad",
                "--bind", str(root / "out"), "/out", "--chdir", "/input",
                "--setenv", "HOME", "/tmp", "--setenv", "QT_QPA_PLATFORM", "offscreen",
                binary, "--export-format", "binstl", "-o", "/out/mesh.stl", "/input/model.scad"]
        # Do not buffer arbitrary model-generated echo output in memory.
        with (root / "stderr").open("w+b") as log:
            try:
                done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log, timeout=65)
            except subprocess.TimeoutExpired as exc:
                raise InvalidModel("OpenSCAD render exceeded 65 seconds") from exc
            log.seek(0)
            diagnostic = log.read(2048).decode(errors="replace")
        if diagnostic.startswith(("bwrap:", "prlimit:")) or "error while loading shared libraries" in diagnostic:
            raise RuntimeError(f"Renderer infrastructure failed: {diagnostic[:300]}")
        if done.returncode or not (root / "out/mesh.stl").is_file():
            raise InvalidModel("OpenSCAD did not export a solid")
        shutil.copyfile(root / "out/mesh.stl", output)


def solid_from_stl(path):
    # Binary STL is triangle soup. Identify vertices by their exact serialized XYZ.
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(84)
        if len(header) != 84:
            raise InvalidModel("incomplete STL")
        count, = struct.unpack_from("<I", header, 80)
        if not 4 <= count <= MAX_TRIANGLES or size != 84 + count * 50:
            raise InvalidModel("invalid STL length or triangle count")
        dtype = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("tag", "<u2")])
        corners = np.fromfile(stream, dtype=dtype, count=count)["corners"].reshape(-1, 3)
    if not np.isfinite(corners).all():
        raise InvalidModel("nonfinite STL coordinates")
    points, indices = np.unique(corners, axis=0, return_inverse=True)
    mesh = mf.Mesh(np.ascontiguousarray(points, dtype=np.float32),
                   np.ascontiguousarray(indices.reshape(-1, 3), dtype=np.uint32))
    solid = mf.Manifold(mesh)
    if solid.status() != mf.Error.NoError or solid.is_empty():
        raise InvalidModel("STL does not describe a closed oriented manifold")
    parts = solid.decompose()
    if len([part for part in parts if part.volume() > 0]) != 1 or solid.volume() <= 0:
        raise InvalidModel("expected one connected solid with positive volume")
    return solid


def grade(case, submission, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="print3d-reference-") as tmp:
        reference = Path(tmp) / "reference.stl"
        try:
            render(case.reference.encode(), reference)
            expected = solid_from_stl(reference)
        except InvalidModel as exc:
            raise RuntimeError(f"Invalid reference for level {case.level}: {exc}") from exc
        try:
            source = read_source(submission)
            render(source, output / "model.stl")
            actual = solid_from_stl(output / "model.stl")
        except InvalidModel as exc:
            return {"score": 0, "reason": str(exc)}
        missing, extra = expected - actual, actual - expected
        if missing.status() != mf.Error.NoError or extra.status() != mf.Error.NoError:
            raise RuntimeError("The mesh comparison failed")
        volumes = [part.volume() for part in (missing, extra)]
        if not np.isfinite(volumes).all():
            raise RuntimeError("The mesh comparison returned a nonfinite volume")
        volumes = [max(0.0, volume) for volume in volumes]
        passed = max(volumes) <= case.tolerance + VOLUME_ROUNDOFF_MM3
        return {"score": int(passed), "missing_mm3": volumes[0],
                "extra_mm3": volumes[1], "tolerance_mm3": case.tolerance}
