"""Generate deterministic non-anatomical patterns in a MATLAB v7.3-style HDF5 struct."""
import io
import h5py
import numpy as np

def fixture(pid, label, image, mask=1):
    out = io.BytesIO()
    with h5py.File(out, "w") as f:
        g = f.create_group("cjdata")
        g.attrs["MATLAB_class"] = np.bytes_("struct")
        if pid is not None:
            units = np.frombuffer(pid.encode("utf-16-le"), dtype="<u2")
            g.create_dataset("PID",data=units[:,None]).attrs["MATLAB_class"] = np.bytes_("char")
        g.create_dataset("label", data=[[label]]).attrs["MATLAB_class"] = np.bytes_("double")
        g.create_dataset("image", data=np.asarray(image).T)
        g.create_dataset("tumorMask", data=np.full((2,2), mask))
        g.create_dataset("tumorBorder", data=[1,2,3,4])
    out.seek(0)
    return out

def records():
    rng = np.random.default_rng(22040)
    index = 0
    for label, count in enumerate((10, 14, 10), start=1):
        for p in range(count):
            for _ in range(2+p%3):
                a = rng.integers(0,30,(35,43),dtype=np.uint16)
                offset = (label-1)*12 + 2
                a[8:24,offset:offset+8] += 160
                index += 1
                yield f"{index}.mat", fixture(f"fixture-{label}-{p:03}",label,a)
