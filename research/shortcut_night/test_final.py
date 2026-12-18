import unittest
import numpy as np
from final_cache import groups, aggregate
from final_score import directions,grouped,risks,select
from physical_score import predict


class Final(unittest.TestCase):
    def test_visible(self):
        q = np.array([[0,31]])
        c = np.array([[1,30,60]])
        m = groups(q,c)
        v = np.array([[[1.],[3.],[5.]]])
        np.testing.assert_array_equal(m.sum(-1),[[[3,1,2],[3,1,1]]])
        np.testing.assert_allclose(aggregate(v,m)[...,0],[[[3,1,4],[3,3,1]]])
        with self.assertRaises(AssertionError):
            groups(q,np.array([[0]]))
        a = aggregate(v,groups(np.array([[95]]),c))
        np.testing.assert_allclose(a[...,0],[[[3,0,0]]])

    def test_direction(self):
        sign = np.tile([-1,0,1,1],(100,1))
        tr = np.arange(100)<50
        v = np.tile(np.array([1.,2.,4.,6.])[None,:,None],(100,1,1))
        true = directions(sign,tr,0)
        np.testing.assert_allclose(grouped(v,true)[0],[1,5,2,4])
        for j in range(1,4):
            m = directions(sign,tr,j)
            np.testing.assert_array_equal(m.sum(2),true.sum(2))
            np.testing.assert_array_equal(m.sum(1),1)
            self.assertFalse(np.array_equal(m[:50],m[50:]))
            np.testing.assert_array_equal(m,directions(sign,tr,j))
        np.testing.assert_array_equal(grouped(v,directions(sign*0,tr,0))[:,-1],0)

    def test_equal_ridge_and_zero(self):
        rng = np.random.default_rng(81)
        x,y,z = [rng.normal(size=(120,k)) for k in [6,2,8]]
        tr = np.arange(120)<80
        who = np.arange(120)//4
        blocks = [x[:,:2],x[:,2:]]
        obs = risks(blocks,z,y,tr,~tr,who,[0.,1/3])
        u = (y-y[tr].mean(0))/y[tr].std(0)
        for w,b in [(0.,blocks),(1/3,blocks+[z])]:
            e = (predict(b,u,tr)-u[~tr])**2
            np.testing.assert_allclose(obs[w],e.reshape(10,-1).mean(1))

    def test_cv_no_outer_leak(self):
        rng = np.random.default_rng(9)
        x,y,z = [rng.normal(size=(80,3)) for _ in range(3)]
        tr = np.arange(80)<60
        who = np.arange(80)//4
        before = select([x,x],z,y,tr,who)
        for v in (x,y,z):
            v[~tr] *= -150
        after = select([x,x],z,y,tr,who)
        self.assertEqual(before[:2],after[:2])
        np.testing.assert_allclose(before[2],after[2])

    def test_same_preserved(self):
        sign = np.tile([-1,0,1,0],(200,1))
        tr = np.arange(200)<100
        m = directions(sign,tr,1,keep_same=True)
        ref = directions(sign,tr,0)
        np.testing.assert_array_equal(m[:,2],ref[:,2])
        np.testing.assert_array_equal(m.sum(2),ref.sum(2))
        self.assertFalse(np.array_equal(m,ref))
