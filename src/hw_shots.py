import numpy as np


def bits(d, meta, j):
    from qiskit.primitives.containers import BitArray
    z = np.load(f"{d}/bits_{meta['pubs'][j]['backend']}.npz")
    b = BitArray(z[f"p{j}"], int(z["num_bits"])).to_bool_array(order="little")
    return (1 - 2 * b.astype(np.int8)).astype(np.int8)


def per_shot(zz, sets):
    return np.stack([np.prod(zz[:, list(s)], axis=1) for s in sets], 1).astype(np.int8)
