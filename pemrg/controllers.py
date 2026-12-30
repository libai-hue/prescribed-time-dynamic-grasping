# -*- coding: utf-8 -*-
"""与对象无关的控制器适配（原单文件第 2 节）。

三种文献方法（EP22 / Z25 / Y22）的关节空间适配，以及 2 ms 内环 / 20 ms 视觉时钟的
通用适配器 Controller。本模块只依赖 numpy 与标准库，不依赖 MuJoCo 或具体对象模型。
"""
# ── 2. 三个文献方法的关节空间适配。Settings 是底层默认值，实际配置以上方 PARAM 为准。 ──
from dataclasses import dataclass
from math import comb, factorial
from collections import deque
import numpy as np

METHODS = ("DCQ", "EP22", "Z25", "Y22")
LABELS = ("PEMRG–DCQ", "Espitia–Perruquetti", "Zheng et al.", "Yang et al.")

@dataclass(frozen=True)
class Settings:
    dt: float = .002  # 控制周期 s，和 k%2 同步；改大降低更新频率
    hold: float = .020  # 视觉更新周期 s，增大会使观测更稀疏
    h: float = .020  # 输入延迟 s，增大需要同步延长命令队列
    c0: float = .8
    r1: float = 1.  # EP 第一极点因子，增大会加强比例和速度反馈
    r2: float = 2.  # EP 第二极点因子，两个因子的乘积影响位置反馈
    freeze: float | None = None
    post_ratio: float = .80
    freeze_with_h: bool = False  # 为真时按含执行延迟的总时间确定冻结点
    k1: float = 4.
    k2: float = 4.
    k3: float = 4.  # Z25 观测修正增益，增大加快扰动估计，也更敏感于测量噪声
    k4: float = 4.  # Z25 辅助误差恢复增益，增大加快辅助状态回归
    h1: float = .1  # 位置障碍反馈系数，加大会加强接近边界时的纠偏
    h2: float = .1  # 速度障碍反馈系数，加大会提高边界附近的力矩需求
    p: float = .95  # 符号幂指数，0 到 1 之间越小对微小误差的纠正越强
    a: float = 4.  # 性能边界初始额外宽度，越大初始约束越宽松
    b: float = .2  # 性能边界最小宽度，过小可触发障碍坐标越界
    m: float = 2.  # 边界收缩指数，增大会加快前段收缩
    kappa: float = 1.  # 截止后的观测器系数，影响到时后的扰动估计
    observer_window: int = 10
    delay_frames: int = 5
    pole: float = .98
    K: float = (1-2/3)/.06
    inner: float = 50.  # Y22 速度内环增益，过大可能放大噪声或引发振荡

def settings(profile="main"):
    if profile.startswith("{"):
        import json
        return Settings(**json.loads(profile))
    changes = {"main": {}, "ep95": {"freeze": .95}, "ep90": {"freeze": .9},
               "ep_paper": {"freeze":.95,"freeze_with_h":True}, "ep70": {"freeze": .70},
               "ypaper": {"pole": 2/3}, "y96": {"pole": .96}, "y97": {"pole": .97}, "y99": {"pole": .99},
               "yscaled": {"pole": (2/3)**(1/3)},
               "zshort": {"observer_window": 1}, "zlong": {"observer_window": 20}}
    return Settings(**changes[profile])

def ep_gains(t, H, p):
    """Espitia & Perruquetti, (2),(39),(60), pp. 2792–93, n=2.

    H is the command horizon, not the physical delay-inclusive deadline.
    Evaluate the singular law only before H. At H switch to finite feedback.
    """
    if p.freeze is None:
        if not 0 < p.post_ratio < 1:
            raise ValueError("post_ratio must lie in (0, 1)")
        clock = t if t < H else p.post_ratio * H
    else:
        stop = p.freeze*(H+p.h*int(p.freeze_with_h))
        if not 0 < stop < H:
            raise ValueError("EP22 freeze time must lie in (0, H)")
        clock = min(t, stop)
    c = (p.c0*H/(H-clock))**2
    return p.r1*p.r2*c*c, (p.r1+p.r2)*c - 2*np.sqrt(c)/(p.c0*H)

def advance(q, v, acc, dt):
    """Exact ZOH double-integrator predictor, oldest input first, Eq. (60)."""
    n = len(acc)
    if n == 0:
        return q.copy(), v.copy()
    acc = np.asarray(acc)
    return q+n*dt*v+dt**2*((np.arange(n,0,-1)-.5)@acc), v+dt*acc.sum(0)

def inverse_advance(qplus, vplus, acc, dt):
    """Recover controller-time state from the already known delay-line input."""
    n = len(acc)
    if not n:
        return qplus.copy(), vplus.copy()
    v = vplus - dt*np.sum(acc,axis=0)
    return qplus-n*dt*v-dt**2*((np.arange(n,0,-1)-.5)@np.asarray(acc)), v

def power(x, p):
    return np.sign(x)*abs(x)**p

def barrier(x):
    """Gamma, Upsilon, and derivative of Upsilon Gamma in (16)–(20)."""
    if not np.all(abs(x)<1):
        raise FloatingPointError("Zheng performance coordinate outside (-1,1)")
    y = 2/(1-x*x)
    z = np.log1p(x) - np.log1p(-x)
    return y*z, y**2*(1+x*z)

def implicit_observer(old, target, dt, gain, mu):
    """Backward Euler incl. the set-valued sign at zero in (25),(30)."""
    dx = old-target
    return target + np.sign(dx)*np.maximum(abs(dx)-gain*dt,0)/(1+dt*gain*(1+mu))

class Zheng:
    """Single robot, (2)–(9),(12)–(20),(23),(25)–(30). No leader network."""
    def __init__(self, n, T, p):
        self.T, self.p = T,p
        self.rho, self.lam, self.sigma, self.dhat, self.zeta = np.zeros((5,n))
        self.zero = np.zeros(n)
        self.queue = deque([(self.zero,self.zero)]*round(p.h/p.dt))
        self.prev = None
        self.obs = deque(maxlen=p.observer_window)

    def step(self,t,e1,e2,M):
        p,H = self.p, self.T
        dt = p.dt
        x = max(0,1-t/H)
        w = p.a*x**p.m+p.b
        dw = -p.a*p.m/H*x**(p.m-1)
        mu = x**(-p.m) if t<H-1.e-12 else p.kappa
        # Residual v and the actual minus requested torque at the delayed tick.
        delayed, mismatch = self.queue.popleft()
        terms = np.linalg.solve(M,np.stack((self.sigma,mismatch,delayed+mismatch),axis=1))
        sig, anti, applied = terms.T
        # Estimate psi without plant disturbance or true acceleration.
        # Delta tilde(zeta)/dt and the k4 terms are evaluated consistently
        # with the preceding interval in (26),(27). Average the resulting
        # acceleration observations over the last W *available* intervals.
        if self.prev is None:
            self.zeta = e2.copy()
            target = self.dhat.copy()
        else:
            tilde_prev, restoring_prev, old_est = self.prev
            psi = (self.zeta-e2-tilde_prev)/dt+restoring_prev
            self.obs.append(old_est-psi)
            target = np.mean(self.obs,axis=0)
            self.dhat = implicit_observer(self.dhat,target,dt,p.k3,mu)
        tilde = self.zeta-e2
        restoring = p.k4*(tilde+power(tilde,p.p))
        self.prev = (tilde,restoring,self.dhat.copy())
        zeta_before = self.zeta.copy()
        self.zeta = self.zeta+dt*(-restoring+applied+self.dhat)
        rho_dot = self.lam-p.k1*self.rho
        x1 = (e1-self.rho)/w
        f1, fp1 = barrier(x1)
        alpha = -p.k1*e1-p.h1*f1
        x1_dot = (e2-rho_dot-x1*dw)/w
        da = -p.k1*e2-p.h1*fp1*x1_dot
        ebar = e2-alpha
        x2 = (ebar-self.lam-sig)/w
        f2,_ = barrier(x2)
        a = -p.k2*ebar-p.h2*f2+da-self.dhat
        self.current = M@a
        log = dict(mu=mu,envelope=w,ratio1=x1,ratio2=x2,alpha=alpha,dalpha=da,
                   Dhat=self.dhat.copy(),Dsample=target,zeta=zeta_before,zeta_next=self.zeta.copy(),
                   e1=e1,e2=e2,M=M.copy(),
                   sigma=self.sigma.copy(),rho1=self.rho.copy(),lam=self.lam.copy(),
                   v_res=self.current,delayed_res=delayed,delayed_sat_delta=mismatch)
        self.rho = self.rho+dt*rho_dot
        self.lam = self.lam+dt*(-p.k2*self.lam+anti)
        self.sigma = self.sigma+dt*(delayed-self.current)
        return a,log
    def commit(self, difference):
        self.queue.append((self.current,difference.copy()))

def yang_matrices(d, pole):
    """Yang et al. (9)–(12). Work in [S,T*D,T²*D1,...,T^(d+1)*Dd].
    Exact exp of the integrator chain, dual Ackermann repeated pole.
    The integrated injection l multiplies the *sampled* innovation.
    """
    n = d+2
    E = np.array([[1/factorial(j-i) if j>=i else 0. for j in range(n)] for i in range(n)])
    O = np.stack([np.linalg.matrix_power(E,k)[0] for k in range(n)])
    ell = np.linalg.matrix_power(E-pole*np.eye(n),n) @ np.linalg.solve(O,np.eye(n)[:,-1])
    # Eq. (14) extrapolates disturbances with binomial, not Taylor, weights.
    N = np.array([[0.]+[float(comb(i,j)) for j in range(d+1)] for i in range(d+2)])
    return E,ell,N

class Yang:
    """Sampled-data TDDO, (12),(14),(15),(17). S is a joint-space feature."""
    def __init__(self,n,p):
        self.p = p
        self.E,self.ell,self.N = yang_matrices(p.delay_frames,p.pole)
        self.Z = np.zeros((p.delay_frames+2,n))
        self.u = np.zeros(n)
        self.hist = deque([np.zeros(n)]*(p.delay_frames+1),maxlen=p.delay_frames+1)
        self.v_end = np.zeros(n)
        self.ubar = np.zeros(n)
        self.j = 0
        self.misses = 0
        self.count = 0
        self.expect = 0
    def sample(self,k,ym):
        p,d = self.p,self.p.delay_frames
        assert k==self.expect and abs(p.h-p.hold)<1e-12
        self.expect += 1
        # The history corresponds to the physical input; the last command
        # takes effect at k. No reference to a command that has yet to issue.
        if k:
            assert self.j==round(p.hold/p.dt)
            self.hist.append(self.ubar.copy())
            self.ubar.fill(0)
            self.j = 0
        applied = np.asarray(self.hist)
        if k<d:
            assert ym is None
            ym = np.zeros_like(self.u) # initial history in (13)
        missing = ym is None
        self.misses += int(missing)
        self.count += int(k>=d and not missing)
        if missing:
            ym = self.Z[0].copy()  # time update only, no fictitious innovation
        D = self.N @ self.Z / p.hold
        shat = ym + p.hold*np.sum(applied[:d]+D[:d],axis=0)
        # One extra, known actuation hold after (15) on these two robots.
        splus = shat+p.hold*(applied[d]+D[d])
        self.u = -p.K*splus-D[d+1]
        innovation = ym-self.Z[0]
        log = dict(ym=ym,innovation=innovation,shat=shat,splus=splus,
                   Dnow=D[d],Dplus=D[d+1],U=self.u.copy(),Z=self.Z.copy(),
                   dropout=missing,initial=k<d,frame_index=k-d,Ulast=applied[-1].copy())
        self.Z = self.E@self.Z + self.ell[:,None]*innovation
        self.Z[0] += p.hold*applied[0]
        return log

    def commit(self, limited_feedback=None):
        # Mean scheduled residual velocity of this delayed hold. Each 2 ms
        # cell uses the nominal first-order inner loop, or the realizable
        # residual acceleration if torque clipping was needed. The history
        # is consumed only after all ten issued cells have been committed.
        p = self.p
        a = p.inner*(self.u-self.v_end) if limited_feedback is None else limited_feedback
        self.ubar += (self.v_end+.5*p.dt*a)*(p.dt/p.hold)
        self.v_end = self.v_end+p.dt*a
        self.j += 1
        return self.ubar.copy()

class Controller:
    """Plant-independent adapter for the 2 ms inner and 20 ms visual clocks."""
    def __init__(self,method,n,T,command_horizon,pre,profile="main"):
        self.p = p = settings(profile)
        self.method,self.H = method,command_horizon
        self.records = []
        self.z = Zheng(n,T,p) if method=="Z25" else None
        self.y = Yang(n,p) if method=="Y22" else None
        self.acc = deque([np.asarray(pre).copy()]*round(p.h/p.dt), maxlen=round(p.h/p.dt))
        self.M = None
        self.i = 0
        self.ys = {}
        assert method in METHODS[1:] and 0<command_horizon<=T
    def step(self,t,qp,vp,ref_now,ref_app,M=None,visual=None):
        p=self.p
        assert abs(t-self.i*p.dt)<1e-9
        q0,v0 = inverse_advance(qp,vp,self.acc,p.dt)
        qr,vr,ar=ref_app
        e,ed=qp-qr,vp-vr
        self.M = M
        if self.method=="EP22":
            kp,kd=ep_gains(t,self.H,p)
            a=-kp*e-kd*ed
            frozen = p.freeze is not None and t >= (self.H+p.h*int(p.freeze_with_h))*p.freeze
            diag=dict(kp=kp,kd=kd,frozen=frozen)
        elif self.method=="Z25":
            a,diag=self.z.step(t,q0-ref_now[0],v0-ref_now[1],M)
        else:
            stride=round(p.hold/p.dt)
            if self.i%stride==0:
                self.ys = self.y.sample(self.i//stride,visual)
            a=p.inner*(self.y.u-ed)
            diag=self.ys
        self.i+=1
        self.records.append(dict(t=t,q_now=q0,v_now=v0,q_plus=qp,v_plus=vp,
                            q_ref=qr,v_ref=vr,a_ref=ar,feedback=a,**diag))
        self.issued = ar+a
        return self.issued
    def commit(self,raw,sent,bias=None):
        diff = sent-raw
        if self.z is not None:
            self.z.commit(diff)
        # Reconstruct the acceleration corresponding to the limited command.
        clipped = bool(np.any(diff))
        if clipped:
            assert bias is not None
            eff = np.linalg.solve(self.M,sent-bias)
        else:
            eff = self.issued
        if self.y is not None:
            current = self.y.commit(eff-self.records[-1]['a_ref'] if clipped else None)
            self.records[-1].update(Ubar_partial=current)
        self.acc.append(eff)
        self.records[-1].update(tau_request=raw,tau_issued=sent,a_history=eff)
        return eff
    def data(self):
        return {k:np.asarray([r[k] for r in self.records]) for k in self.records[0]}
