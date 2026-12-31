# -*- coding: utf-8 -*-
"""任务层：正逆运动学、轨迹、PEMRG–DCQ 反馈律与发送/接收优化（原单文件第 3 节）。

与 MuJoCo 的耦合只出现在 workspace()/fk()/dynamics()：它们通过
mujoco_env.panda_env.base_model() 取名义模型做运动学与逆动力学计算。
"""
from functools import lru_cache
from time import perf_counter
import numpy as np
from numpy import sin, cos, pi
from numpy.linalg import norm
import mujoco as mj

from .config import AX, AY, DEADLINE, END_MS, DT, HEIGHT, M, LIMIT, COUNTS
from mujoco_env.panda_env import base_model

# 时间网格与 DCQ 系数：由 configure() / trial() 改写；FIGURE_EIGHT 由 place() 置 True。
# 其他模块必须按 task.T / task.KT / task.H_MS 读取，不能按值 from-import，否则拿到的是改写前的旧值。
T = 5.98
H_MS = 5980
K0, KT = np.array([225.,30.]), np.array([640.,64.])
# Task-space gains are dimensionless parameters of the paper's PEMRG block.
# They are kept separate from the legacy joint-reference DCQ gains below.
TASK_K0 = np.array([225.,30.])
TASK_KAPPA = np.array([300.,100.])
TASK_ROBUST_KP = 100.
TASK_ROBUST_KD = 40.
TASK_TORQUE_BLEND = .01  # task-space residual fraction added to DCQ reference torque
BOX = .003
FIGURE_EIGHT = False

def configure(pole0=15, box_rad=.003, horizon_s=5.98):
    """Set all plant-independent DCQ clocks and coefficients for this job."""
    global T, H_MS, K0, BOX
    T=float(horizon_s)
    H_MS=round(1000*T)
    assert H_MS == 5980 and abs(H_MS*.001-T)<1e-12
    K0=np.array([float(pole0)**2,2.*pole0])
    BOX=float(box_rad)

def gain(x):
    # x 是归一化指令时间，K 计算反馈，L 推进两维内部记忆。截止后增益保持终值。
    x = np.clip(x,0,1)
    q, d = 1-x+sin(2*pi*x)/(2*pi), cos(2*pi*x)-1
    H = x+sin(pi*x)/pi
    inv = np.linalg.inv([[q+H,0],[d,q*q+H]])
    K = (np.array([-2*pi*sin(2*pi*x),3*q*d])-q**3*K0-H*KT) @ inv
    L = ((1+cos(pi*x))*np.eye(2)+H*q*np.vstack(([0,1],-K0))) @ inv
    return K,L


def weights():
    # 从终端反向积分伴随方程，估计当前修正对终端关节位置的影响。
    def adj(x,v):
        K,L = gain(x)
        A = np.vstack(([0,1,0,0],np.r_[K,K+KT],np.hstack((L,L))))
        return A.T @ v / H_MS
    W = np.zeros((4,(H_MS+1)))
    W[0,-1] = 1
    for i in range(H_MS,0,-1):
        a = W[:,i]
        b = adj(i/H_MS,a)
        c = adj((i-.5)/H_MS,a+b/2)
        d = adj((i-.5)/H_MS,a+c/2)
        e = adj((i-1)/H_MS,a+d)
        W[:,i-1] = a+(b+2*c+2*d+e)/6
    assert norm(W[:2,0]) < 1e-7
    return W


def servo(t):
    a = np.minimum(DEADLINE,t)*2*pi/DEADLINE
    g = 9-cos(a)
    return 2*g**2,3*g-2*pi/DEADLINE*sin(a)/g


def tray(t):
    """Horizontal position and analytical velocity before vibration, SI units."""
    if not FIGURE_EIGHT:
        zero = np.zeros_like(t)
        return .45-.17*cos(t/2), zero, .085*sin(t/2), zero
    # Half-cosine start, one loop in 6 s, continuous motion through release.
    ramp = .5  # 起动平滑时长 s，延长起动会提高后续匀速段的角速度
    w = 2*pi/(DEADLINE-ramp/2)
    u = np.clip(t, 0., ramp)
    angle = w*(.5*(u-ramp/pi*sin(pi*u/ramp))+np.maximum(t-ramp,0.))
    rate = .5*w*(1-cos(pi*u/ramp))
    return (.36+AX*sin(2*angle), -AY*cos(angle),
            2*AX*cos(2*angle)*rate, AY*sin(angle)*rate)


def goal(t):
    x = np.clip(t/DEADLINE,0,1)
    px,py,_,_ = tray(t)
    return np.array([px,py,HEIGHT+.2*(1-x+sin(2*pi*x)/(2*pi))])


def ik(p):
    # 固定第三、第五关节为零，手掌朝下。由 Panda 两段臂长和肘偏置解平面三角形。
    # 托盘运动在原有世界坐标系内，TCP 位于手掌下方 103 mm 的两指之间。
    x,y,z=p
    r=np.hypot(x,y)-.088
    h=z+.107+.103-.333
    l1,l2=np.hypot(.316,.0825),np.hypot(.384,.0825)
    c=(r*r+h*h-l1*l1-l2*l2)/(2*l1*l2)
    if np.any(abs(c)>=1):raise ValueError('Panda 目标不可达，请减小轨迹幅值')
    beta=np.arccos(c)
    a=np.arctan2(y,x)
    b=np.arctan2(r,h)-np.arctan2(l2*sin(beta),l1+l2*cos(beta))-np.arctan2(.0825,.316)
    d=-beta-np.arctan2(.0825,.316)-np.arctan2(.0825,.384)
    return np.array([a,b,a*0,d,a*0,b-d,a+pi/4])

@lru_cache(None)
def workspace():
    model=base_model()
    return model,mj.MjData(model),np.empty((3,model.nv)),np.empty((model.nv,model.nv))

def fk(q):
    model,d,jac,_=workspace()
    d.qpos[:7]=q
    mj.mj_kinematics(model,d)
    mj.mj_comPos(model,d)
    point=d.body('hand').xpos+d.body('hand').xmat.reshape(3,3)[:,2]*.103
    mj.mj_jac(model,d,jac,None,point,model.body('hand').id)
    return point,jac[:,:7].copy(),d.body('link4').xpos.copy()

def dynamics(q,v,holding):
    # 在预测的执行时刻计算名义质量矩阵、科氏和重力项。补偿额外 120 g 名义静载。
    model,d,jac,H=workspace()
    d.qpos[:7],d.qvel[:7]=q,v
    d.qpos[7:9]=.016
    mj.mj_forward(model,d)
    mj.mj_fullM(model,d,H)
    bias=d.qfrc_bias[:7]-d.qfrc_passive[:7]
    if holding:
        mj.mj_jacSite(model,d,jac,None,model.site('tcp').id)
        bias+=.12*9.81*jac[2,:7]
    return H[:7,:7].copy(),bias

def path(t,bias):
    if np.ndim(t):
        bias = bias[:,None]
    q,l,r = (ik(goal(t+h)+bias) for h in (0,-DT,DT))
    return q,(r-l)/(2*DT),(l+r-2*q)/DT**2


def home_path(elapsed, q_start, v_start, home, duration=1.2):
    """五次插值，衔接预计执行时的关节速度，归位后保持静止。"""
    if elapsed >= duration:
        return home, np.zeros_like(home), np.zeros_like(home)
    u = elapsed / duration
    shift = home - q_start
    f = 10*u**3 - 15*u**4 + 6*u**5
    df = 30*u**2*(1-u)**2
    ddf = 60*u*(1-u)*(1-2*u)
    g = u - 6*u**3 + 8*u**4 - 3*u**5
    dg = 1 - 18*u**2 + 32*u**3 - 15*u**4
    ddg = -36*u + 96*u**2 - 60*u**3
    return (q_start + f*shift + duration*g*v_start,
            df*shift/duration + dg*v_start,
            ddf*shift/duration**2 + ddg*v_start/duration)


def score(W,k,step,X,Z):
    i,j = min(k,H_MS),min(k+step,H_MS)
    return np.hstack((X,Z)) @ W[:,i],W[0,j]-W[0,i]


def sender(t,Q,V,bias,m,h,C,timeout=None):
    start = perf_counter()
    n = max(1,min(10,round((END_MS*.001-t)/.02)))  # 最多预测 10 个发送周期。增大会增加每次优化的计算量
    ts = t+np.arange(n)*.02
    q,v,a = path(ts,bias)
    kp,kd = servo(ts)
    base = q+(a+kd*v)/kp
    if m != 1:
        return base[:,0],np.zeros(7),False,1000*(perf_counter()-start)
    p,w = np.r_[Q,np.zeros(n)],np.r_[V,np.zeros(n)]
    ref = ik(goal(t+np.arange(1,10*n+1)*.002)+bias[:,None])
    Y = np.empty((10*n,7+n))
    for k in range(n):
        u = np.r_[base[:,k],np.zeros(n)]
        u[7+k] = 1
        for j in range(10*k,10*k+10):
            acc = kp[k]*(u-p)-kd[k]*w
            p = p+.002*w+.000002*acc
            w = w+.002*acc
            Y[j] = p
            Y[j,:7] -= ref[:,j]
    F = Y[:,7:]
    H,g = .2*(F.T@F)+.01*np.eye(n),.2*F.T@Y[:,:7]  # 增大正则项 .01 会抑制修正幅度，增大跟踪权重 .2 会更重视预测误差
    lo = np.full((n,7),-BOX)
    hi = -lo
    if m == 1 and abs(C)>1e-14:
        width = (abs(h)-.9*np.minimum(abs(h),abs(C)*BOX))/abs(C)
        lo[0] = np.maximum(-BOX,-h/C-width)
        hi[0] = np.minimum(BOX,-h/C+width)
    z = np.zeros_like(lo)
    for it in range(1,10001):
        prev = z.copy()
        for j in range(n):
            z[j] = np.clip(z[j]-(H[j]@z+g[j])/H[j,j],lo[j],hi[j])
        if abs(z-prev).max()<1e-9:
            break
    ms = 1000*(perf_counter()-start)
    fail = (ms>50 if timeout is None else timeout) or it==10000 or bool(np.any(lo>hi+1e-10))
    return base[:,0],np.zeros(7) if fail else z[0],fail,ms


def receive(h,C,delta,tau,slope,timeout=None):
    # 求可行比例区间与 [0,1] 的交，再最小化终端预测误差；没有收到包时不自行产生方向。
    # Panda 惯量矩阵含非对角项。因此先把整条修正方向映射到七维力矩，再求公共比例。
    l,u=0.,1.
    for t,v,lim in zip(tau,slope@delta,LIMIT):
        if abs(v)<1e-14:
            if abs(t)>lim:return np.zeros(7),False,True,0.
        else:
            x,y=(-lim-t)/v,(lim-t)/v
            l,u=max(l,min(x,y)),min(u,max(x,y))
    if l>u:return np.zeros(7),False,True,0.
    a=C*delta
    alpha=-(h@a)/(a@a) if a@a>0 else 1.
    return delta*np.clip(alpha,l,u),False,False,0.


class TaskSpacePEMRG:
    """Task-space PEMRG block from main_1.tex (251)--(299).

    The controller state is one two-state auxiliary variable per task axis.
    ``xhat`` is ordered as ``[e_P, T * e_dot_P]`` and is reconstructed from
    delayed relative-position frames by :func:`reconstruct_task_state` in the
    experiment loop.  The output is the virtual task acceleration ``u_v``.
    """
    def __init__(self, axes=3, tau_v=.12, kappa=None):
        self.axes = int(axes)
        self.tau_v = float(tau_v)
        # The paper leaves k_p, k_v and kappa as fixed design parameters.
        # Reuse the validated DCQ pole pair for a single, explicit source of
        # gains rather than silently retaining the former joint-space law.
        self.k0 = TASK_K0.copy()
        self.kappa = TASK_KAPPA.copy() if kappa is None else np.asarray(kappa,float)
        self.A0 = np.array([[0.,1.],[-self.k0[0],-self.k0[1]]])
        self.zeta = np.zeros((self.axes,2))
        self.last = None

    def reset(self):
        self.zeta.fill(0.)
        self.last = None

    def step(self, t, xhat, dt):
        """Advance the auxiliary state and return ``(u_v, diagnostics)``."""
        xhat = np.asarray(xhat,float)
        if xhat.shape != (self.axes,2):
            raise ValueError(f'task-space state must have shape {(self.axes,2)}, got {xhat.shape}')
        theta = float(np.clip(t/T,0.,1.))
        q = 1-theta+sin(2*pi*theta)/(2*pi)
        qp = cos(2*pi*theta)-1
        qpp = -2*pi*sin(2*pi*theta)
        H = theta+sin(pi*theta)/pi
        Hp = 1+cos(pi*theta)
        Me = np.array([[q,0.],[qp,q*q]])
        Ne = Me+H*np.eye(2)
        # Ne is uniformly nonsingular on [0,1] by Lemma 1 in the paper.
        cdec = np.linalg.solve(Ne, (xhat+self.zeta).T).T
        chi_arg = min(1., max(0., (T-t)/self.tau_v))
        chi = 1-chi_arg+sin(2*pi*chi_arg)/(2*pi)
        w = 1-H*chi
        c = w*cdec+chi*self.zeta
        g = np.array([qpp,3*q*qp])-q**3*self.k0
        vp = c@g + (self.zeta-H*c)@self.kappa
        Ktask = (g-H*self.kappa)@np.linalg.inv(Ne)/(T*T)
        zeta_prime = (c @ (Hp*np.eye(2)+H*q*self.A0).T)
        self.zeta += (float(dt)/T)*zeta_prime
        uv = vp/(T*T)
        # Residual task-space damping handles the explicitly simulated
        # actuation delay and grasp compliance, which are outside the nominal
        # fixed-grasp theorem but present in the MuJoCo plant.
        uv += -TASK_ROBUST_KP*xhat[:,0]-TASK_ROBUST_KD*xhat[:,1]/T
        self.last = dict(theta=theta,q=q,H=H,chi=chi,w=w,c=c.copy(),cdec=cdec.copy(),
                         zeta=self.zeta.copy(),vp=vp.copy(),uv=uv.copy(),K=Ktask.copy())
        return uv, self.last


def task_torque(q,v,uv,M,bias,q_home=None,tau_null=None):
    """Map virtual task acceleration to joint torque using Eq. (152).

    The output point is the grasped object center up to a fixed translation,
    so its Jacobian is the hand-point Jacobian returned by :func:`fk`.  The
    finite-difference ``Jdot*v`` is evaluated from the same nominal model as
    the inverse-dynamics drift term.
    """
    q=np.asarray(q,float); v=np.asarray(v,float); uv=np.asarray(uv,float)
    if not all(np.all(np.isfinite(a)) for a in (q,v,uv,M,bias)):
        raise FloatingPointError('non-finite task-space torque input: '
                                 f'q={q}, v={v}, uv={uv}, M={M}, bias={bias}')
    point,J,_ = fk(q)
    eps=1.e-6
    _,Jp,_=fk(q+eps*v)
    _,Jm,_=fk(q-eps*v)
    Jdotv=((Jp-Jm)/(2*eps))@v
    drift=Jdotv-J@np.linalg.solve(M,bias)
    Gamma=J@np.linalg.inv(M)
    gram=Gamma@Gamma.T
    if not np.all(np.isfinite(gram)):
        raise FloatingPointError(f'non-finite task-space Gamma: J={J}, M={M}, Gamma={Gamma}')
    if np.linalg.matrix_rank(gram)<gram.shape[0]:
        raise FloatingPointError('task-space Gamma is rank deficient')
    tau=Gamma.T@np.linalg.solve(gram,uv-drift)
    # The paper treats internal motion separately from the n-dimensional
    # task.  Keep the redundant Panda joints near the experiment's initial
    # posture in the null space so the task-space map remains regular.
    N=np.eye(len(q))-Gamma.T@np.linalg.solve(gram,Gamma)
    if tau_null is not None:
        tau += N@np.asarray(tau_null)
    elif q_home is not None:
        tau += N@(20.*(np.asarray(q_home)-q)-4.*v)
    return tau,dict(J=J.copy(),Jdotv=Jdotv.copy(),drift=drift.copy(),Gamma=Gamma.copy(),
                    uv=uv.copy(),tau_task=tau.copy(),point=point.copy())
