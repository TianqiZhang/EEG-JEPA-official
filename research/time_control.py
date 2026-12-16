"""Exploratory event timing audit for the same MI development trials."""
import sys
import numpy as np
from research.transfer import scores


def main(path):
    d = np.load(path)
    n = len(d["fit"])
    fit = d["fit"].repeat(16)
    people = np.arange(n).repeat(16)
    labels = np.tile(np.repeat([0,1],8),n)
    for k in range(2):
        x = d["x"][:,:,:,k].reshape(-1,19,400).astype("f8")
        for width in [400,100]:
            for offset in range(0,400,width):
                w = x[:,:,offset:offset+width]
                def ba(z):
                    return round(float(scores(z.reshape(len(z),-1),labels,people,fit,16)["by_person"].mean()),3)
                print(k,offset,width,ba(w),ba(w.mean(1)),ba(w-w.mean(1,keepdims=True)),ba(w.mean(2)))


if __name__=="__main__":
    main(sys.argv[1])
