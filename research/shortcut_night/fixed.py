"""Additional reference-scaled R. The original training entry point is untouched."""
import night
from night import *

class Fixed(Treatment):
    def __init__(self,net,arm):
        super().__init__(net,arm)
        panel = torch.load('panel.pt',map_location='cpu',weights_only=False)
        self.ref = torch.tensor(Pool(POOL,100).data[panel['ref']],device='cuda')/100
        self.counter = 0

    @torch.no_grad()
    def calibrate(self):
        self.net.target_encoder.eval()
        h = [teacher(self.net,a) for a in self.ref.split(32)]
        gains = []
        for layer in zip(*h):
            a = torch.cat(layer).float()
            gains.append((a.square().mean()/residual(a).square().mean().clamp_min(1e-12)).sqrt())
        self.net.target_encoder.train()
        self.gains = torch.stack(gains)
        print('scale',self.counter,self.gains.tolist(),flush=True)

    def forward(self,x,c,t,mask,research_features):
        if self.counter%100==0:
            # No change to the dropout RNG for the subsequent training forward.
            with torch.random.fork_rng(devices=[0]),torch.autocast('cuda',enabled=False):
                self.calibrate()
        self.counter += 1
        cp,tp = student(self.net,x,c,t)
        with torch.no_grad():
            h = teacher(self.net,x)
            hc = [pick(v,c) for v in h]
            ht = [pick(residual(v)*g,t) for v,g in zip(h,self.gains)]
            self.rms = torch.stack([v.square().mean().sqrt() for v in ht])
        return (cp,tp,hc,ht),None,None

if __name__=='__main__':
    # Resumable checkpoints are multiples of 100, so first call always recalibrates.
    night.Treatment = Fixed
    digest = sha(__file__)+sha('panel.pt')
    night.sha = lambda path: sha(path)+digest if str(path).endswith('night.py') else sha(path)
    seed = int(sys.argv[1])
    train(seed,'Fixed',20,True)
    train(seed,'Fixed',1000)
    train(seed,'Fixed',4000)
