# -*- coding: utf-8 -*-
"""闭环实验、配对统计与流程编排（原单文件第 6–7 节）。

place() 是 1 ms 物理 / 2 ms 控制 / 20 ms 视觉与通信的同步闭环：环境侧调用
mujoco_env.panda_env 与 mujoco_env.disturbances，控制器侧调用 pemrg.controllers
与 pemrg.task。trial() 生成单条 (工况, 种子, 偏移, 方法) 记录，run() 做四法配对统计。
"""
import csv
import hashlib
import json
import time
from contextlib import ExitStack
from functools import lru_cache
from time import perf_counter

import mujoco as mj
import numpy as np
from numpy import sin, cos, pi
from numpy.linalg import norm

from . import task
from .config import (COUNTS, DEADLINE, DT, DX, DX_MM, END_MS, FIT_HZ, HAND_D, HAND_K, HEIGHT,
                     LIMIT, M, MU, PARAM, POS_TOL, SEED, SEEDS, TASK_SPACE_MODE, TASK_SPACE_ORACLE, VEL_TOL)
from .controllers import Controller, METHODS
from .task import (TaskSpacePEMRG, dynamics, fk, gain, goal, ik, path, receive,
                   score, sender, task_torque, tray, weights)
from mujoco_env.disturbances import external_torque, generate8, joint_friction, speed_noise, vibration
from mujoco_env.panda_env import (Live, base_model, camera, contacts, reset_data, scene, show, step,
                                  wheel_drive)

# ── 6. 主闭环。qpos 顺序为七关节、双指、物体自由关节、小车 XY、三轮转角。没有读取历史结果。 ──
def place(m,seed,W,profile='main',tape=None,pilot=None,dx_mm=0,off=False,stress=True,display="none",out=None):
    task.FIGURE_EIGHT = True
    assert pilot is not None and isinstance(stress,bool)
    assert not off or m==1
    D = pilot.copy()
    assert 1<=m<=4
    # 共享传感器与执行延迟。只有 DCQ 使用额外发送包，另外三法的修正量恒为零。
    ctrl = None if m==1 else Controller(METHODS[m-1],7,DEADLINE,task.T,np.zeros(7),profile)
    arrival = D['refArrival'] = D['refArrival'][0].astype(int)
    ph,err,drop,obs = (D[k] for k in ('ph','err','drop','arrivals'))
    frames,age = D['frames'].astype(int),D['age'].astype(int)
    mass,Mt,fr = float(D['mass']),D['inertia'],D['friction']
    N = END_MS+1
    packets = END_MS//20
    t = np.arange(N)*DT
    # 同一种子生成相同速度噪声，无扰组归零。
    noise = speed_noise(seed,N,stress)
    lb,ub=base_model().jnt_range[:7].T
    wig,dwig = vibration(t,ph[2])
    if not stress:wig.fill(0.);dwig.fill(0.)
    target = goal(t)
    target[0] += wig
    rail = target.copy()
    rail[2] = HEIGHT
    rv = np.zeros((3,N))
    px,py,vx,vy = tray(t)
    rv[0],rv[1] = vx+dwig,vy
    Q,V,U,tor = np.zeros((4,7,N))
    obj,vel = np.zeros((2,3,N))
    obj[:,0] = [.2808797897937932,7.158522961588698e-6,.4838765716636424]
    vel[:,0] = [-6.154158684610778e-6,5.70202922706429e-6,-3.359550337450307e-5]
    obj[:2,0] = .34, -.055
    obj[0,0] += dx_mm*.001
    Q[:,0] = ik(obj[:,0])
    p0,J,_ = fk(Q[:,0])
    V[:,0]=np.linalg.pinv(J)@vel[:,0]
    assert norm(p0-obj[:,0])<1e-7,(p0,obj[:,0])
    Z = np.zeros((7,2))
    finger,fm,normal,grip,gap,offset,refAge,camAge,margin,boxms = np.zeros((10,N))
    sat,collision,gate = np.zeros((3,N),bool)
    rel = detach = np.inf
    home_start = None
    dwell = proj = timeouts = fail = pk = obsid = 0
    prop,cent = np.zeros((2,7,packets))
    tim = np.zeros(packets)
    dy,dx = np.zeros((3,len(frames))),np.zeros(len(frames))
    # Task-space visual measurements and virtual-input history used by the
    # two-frame reconstruction in main_1.tex (171)--(184).  The history is
    # deliberately causal and contains no future plant state.
    task_z = np.full((3,len(frames)),np.nan)
    uv_hist = np.zeros((3,N))
    task_ehat = np.zeros((3,N))
    task_edot = np.zeros((3,N))
    task_vel_est = np.zeros(3)
    task_ctrl = TaskSpacePEMRG(3) if m==1 and TASK_SPACE_MODE else None
    task_diag = {}
    valid = []
    pre = dynamics(Q[:,0],V[:,0],True)[1]
    visual = {}
    rawlog,applied,vref,appq,appv,refq = np.zeros((6,7,N))
    send_timeout = np.zeros(packets,bool)
    box_timeout = np.zeros(N,bool)
    act_delta = np.zeros((7,N))
    control_ms = np.zeros(N)
    forecast_a = np.zeros((7,N))

    def encoder(j):
        x = Q[:,j]*COUNTS
        return np.sign(x)*np.floor(abs(x)+.5)/COUNTS

    enc_idx=np.maximum.accumulate(np.maximum(0,np.arange(N)-age))
    omega=2*pi*FIT_HZ
    fit=np.zeros(3)
    slip=np.zeros(3)
    model,data=scene(Mt,mass,MU,HAND_K,HAND_D)
    reset_data(model,data,Q[:,0],V[:,0],obj[:,0],vel[:,0],rail[:,0],rv[:,0])
    fingers=np.zeros((2,N))
    fingers[:,0]=data.qpos[7:9]
    quat=np.zeros((4,N))
    quat[:,0]=data.qpos[12:16]
    wheel_dofs,wheel_rates=wheel_drive(model,data,rv)
    wheels=np.empty((3,N))
    # 与控制指令共用 2 ms 时钟，含 6 s 截止点。只记录名义系数，不参与反馈。
    gain_time=t[0:round(DEADLINE/DT)+1:2]
    coeff=np.full((2,len(gain_time)),np.nan)
    if m==3:  # Z25 仅取显式线性项
        coeff[:]=np.array([ctrl.p.k1*ctrl.p.k2,ctrl.p.k1+ctrl.p.k2])[:,None]
    elif m==4:  # Y22 预测位置通道与内环速度通道，外环 20 ms 保持
        coeff[:]=np.array([ctrl.p.inner*ctrl.p.K,ctrl.p.inner])[:,None]
    screen=None
    resources=ExitStack()
    if display=='live':
        try:
            screen=Live(model,'Panda | '+METHODS[m-1]+(' | Disturbed' if stress else ' | Nominal'))
            resources.callback(screen.close)
        except RuntimeError as display_error:
            print(display_error,'，改为导出 MuJoCo 动图',flush=True)
            display='gif'
    if display=='gif':
        renderer=mj.Renderer(model,height=480,width=640)
        resources.callback(renderer.close)
        screen=(renderer,[],camera())
    start=time.perf_counter()
    try:
        for k,s in enumerate(t):
            # 小车底盘按给定位置和速度驱动，接触力由求解器产生，不把托盘速度真值传给控制器。
            wheels[:,k]=data.qpos[18:21]
            data.qvel[wheel_dofs]=wheel_rates[:,k]
            data.qpos[16:18],data.qvel[15:17]=rail[:2,k],rv[:2,k]
            if screen is not None and k%(50 if display=='gif' else 20)==0:
                show(model,data,k,obj,screen,DT)
                if display=='live':time.sleep(max(0,start+s-time.perf_counter()))
            q,v = Q[:,k],V[:,k]
            tcp,J,el = fk(q)
            tv = J@v
            if k%2==0 and k<N-1:
                tic = perf_counter()
                # 时间戳单调，旧样本不会覆盖新样本。把已知历史指令积分到预计执行时刻。
                j = enc_idx[k]
                qm,vm = encoder(j),V[:,j]+noise[:,j]
                qp,vp = qm.copy(),vm.copy()
                for l in range(j-20,k):
                    if l==k-20:  # predicted state at the present tick, before input delay
                        qnow,vnow = qp.copy(),vp.copy()
                    acc = U[:,l] if l>=0 else 0.
                    qp += DT*vp+.5*DT**2*acc
                    vp += DT*acc
                nominal_M,load=dynamics(qp,vp,not np.isfinite(detach))
                # 脱离后统一使用空载归位控制，保留原有测量与执行延迟。
                if np.isfinite(detach):
                    if home_start is None:
                        home_start = (s, qp.copy(), vp.copy())
                    start_s, q_start, v_start = home_start
                    qr,vr,ar = task.home_path(s-start_s, q_start, v_start, Q[:,0])
                    delta = np.zeros(7)
                    a = ar + 400*(qr-qp) + 40*(vr-vp)
                    raw = nominal_M@a + load
                    a += np.linalg.solve(nominal_M, np.clip(raw,-LIMIT,LIMIT)-raw)
                    camAge[k],refAge[k] = camAge[k-1],refAge[k-1]
                else:
                    # 只消费已经到达且未丢弃的帧，平台取 4 帧平均，物体偏差取 31 帧平均。
                    while obsid<len(obs) and obs[obsid]<=k:
                        r = obsid
                        obsid += 1
                        if drop[r]:
                            continue
                        j = max(0,frames[r])
                        valid.append(r)
                        dy[:,r] = obj[:,j]+err[1:,r]-fk(encoder(j))[0]
                        dx[r] = (vibration(frames[r]/1000,ph[2])[0] if stress else 0.)+err[0,r]
                        # z_v=e_P+nu_v is the measured object-center error
                        # relative to the desired task output.  The platform
                        # measurement error enters only through its X axis.
                        if m==1 and TASK_SPACE_MODE:
                            if frames[r] < 0:
                                task_z[:,r] = obj[:,0]-target[:,0]
                            else:
                                jz = max(0,frames[r])
                                measured_obj = fk(encoder(jz))[0] + dy[:,r]
                                measured_target = target[:,jz].copy()
                                measured_target[0] += err[0,r]
                                task_z[:,r] = measured_obj-measured_target
                        if k>=5500:
                            ids=valid[-40:]
                            stamps=frames[ids]*.001
                            fit=np.linalg.lstsq(np.column_stack((np.sin(omega*stamps),np.cos(omega*stamps),np.ones(len(ids)))),dx[ids],rcond=None)[0]
                            dt=stamps-stamps.mean()
                            slip=dy[:,ids]@dt/(dt@dt)
                        # Delivered, aligned feature only. Same 4/31 valid-frame
                        # front end as the receiver. Release uses causal finger history.
                        if m==4 and frames[r]>=0:
                            shift = dy[:,valid[-31:]].mean(axis=1)
                            measured = np.array([dx[valid[-4:]].mean(),0,0])-shift
                            visual[j] = ik(goal(j*DT)+measured)
                    bias = dy[:,valid[-31:]].mean(axis=1)
                    railbias = dx[valid[-4:]].mean()
                    b = np.array([railbias,0,0])-bias
                    stamp = frames[valid[-1]]/1000
                    camAge[k] = k-frames[valid[-1]]
                    # The proposed task-space path is optional because the
                    # doubled platform trajectory can leave the local regular
                    # domain of the torque map.  The default comparison keeps
                    # the previously validated joint-reference adapter.
                    if m==1 and TASK_SPACE_MODE:
                        try:
                            qr,vr,ar = path(s+.02,b)
                        except ValueError:
                            # Keep the last measured posture if a noisy visual
                            # correction briefly leaves the IK workspace.
                            qr,vr,ar = Q[:,k].copy(),V[:,k].copy(),np.zeros(7)
                    else:
                        qr,vr,ar = path(s+.02,b)
                    X = np.column_stack((qp-qr,task.T*(vp-vr)))
                    if m==1 and not TASK_SPACE_MODE:
                        K,L = gain(s/task.T)
                        if k//2<len(gain_time):
                            coeff[:,k//2]=(-K[0]/task.T**2,-K[1]/task.T)
                    if k%20==0 and not (m==1 and TASK_SPACE_MODE):
                        r = k//20
                        h,C = score(W,k,20,X,Z) if m==1 else (None,None)
                        flag = None if tape is None else bool(tape["send"][r])
                        cent[:,r],prop[:,r],bad,tim[r] = sender(s+.02,qp,vp,b,0 if off else m,h,C,flag)
                        send_timeout[r] = (tim[r]>50 if flag is None else flag) if m==1 and not off else False
                        fail += int(bad)
                    # 发送端每 20 ms 发包，接收端每 2 ms 对最新有效包沿原方向缩放。
                    while pk<packets and arrival[pk]<=k:
                        pk += 1
                    elapsed = k+20-(pk-1)*20
                    if pk==0 or elapsed>102:
                        delta,base,refAge[k] = np.zeros(7),cent[:,0],np.nan
                    else:
                        delta,base,refAge[k] = prop[:,pk-1],cent[:,pk-1],elapsed
                    if m==1 and TASK_SPACE_MODE:
                        # Reconstruct the delayed relative task state from the
                        # two latest distinct acquisition times.  The integral
                        # terms use only virtual inputs already issued.
                        distinct=[]
                        for rr in reversed(valid):
                            if not np.isfinite(task_z[:,rr]).all():
                                continue
                            if not distinct or frames[rr] != frames[distinct[-1]]:
                                distinct.append(rr)
                            if len(distinct)==2:
                                break
                        if len(distinct)==2:
                            r2,r1=distinct[0],distinct[1]
                            j2,j1=max(0,int(frames[r2])),max(0,int(frames[r1]))
                            tc2,tc1=float(frames[r2])*DT,float(frames[r1])*DT
                            spacing=tc2-tc1
                            if spacing<=0:
                                ehat=task_z[:,r2].copy(); edot=np.zeros(3)
                            else:
                                lo=max(0,j1); hi=min(N-1,j2)
                                integ=np.zeros(3)
                                lo=max(0,j1); hi=min(N-1,j2)
                                integ=np.zeros(3)
                                if hi>lo:
                                    idx=np.arange(lo,hi)
                                    integ=(uv_hist[:,idx]*((idx-j1)*DT)).sum(axis=1)*DT/spacing
                                edot=(task_z[:,r2]-task_z[:,r1])/spacing+integ
                                age=max(0,k-j2)
                                ehat=task_z[:,r2]+age*DT*edot
                                if k>j2:
                                    idx=np.arange(max(0,j2),k)
                                    if len(idx):
                                        ehat += (uv_hist[:,idx]*((k-idx)*DT)).sum(axis=1)*DT
                                        edot += uv_hist[:,idx].sum(axis=1)*DT
                        else:
                            ehat=np.r_[obj[:,0]-target[:,0]]
                            edot=vel[:,0]-rv[:,0]
                        if TASK_SPACE_ORACLE:
                            ehat=obj[:,k]-target[:,k]
                            edot=vel[:,k]-rv[:,k]
                        task_ehat[:,k]=ehat
                        task_edot[:,k]=edot
                        xhat=np.column_stack((ehat,task.T*edot))
                        uv,task_diag=task_ctrl.step(s,xhat,2*DT)
                        if k//2<len(gain_time):
                            coeff[:,k//2]=np.abs(task_diag['K'])
                        uv_hist[:,k:min(k+2,N)]=uv[:,None]
                        if not np.all(np.isfinite(qp)) or np.max(np.abs(qp))>100:
                            raise FloatingPointError(f'task-space state diverged at k={k}, s={s}, qp={qp}, vp={vp}, uv={uv}')
                        K,L = gain(s/task.T)
                        a_null = ar+(X@K+Z@(K+task.KT))/task.T**2
                        tau_null = nominal_M@a_null+load
                        tau_task,task_diag=task_torque(qp,vp,uv,nominal_M,load,tau_null=tau_null)
                        if k<task.H_MS:
                            Z += .002/task.T*(X+Z)@L.T
                        # The mapped task torque already contains the nominal
                        # drift compensation from Eq. (152).  Convert it back
                        # to the acceleration command used by the delayed
                        # predictor after applying the common actuator limit.
                        raw=task.TASK_TORQUE_BLEND*tau_task+(1-task.TASK_TORQUE_BLEND)*tau_null
                        limited=np.clip(raw,-LIMIT,LIMIT)
                        a=np.linalg.solve(nominal_M,limited-load)
                        delta=np.zeros(7)
                    elif m==1:
                        a = ar+(X@K+Z@(K+task.KT))/task.T**2
                        if k<task.H_MS and not off:
                            h,C = score(W,k,2,X,Z)
                            flag = None if tape is None else bool(tape["box"][k])
                            delta,to,pr,boxms[k] = receive(h,C,delta,nominal_M@a+load,-nominal_M*K[0]/task.T**2,flag)
                            box_timeout[k] = to
                            timeouts += int(to)
                            proj += int(pr)
                        else:
                            delta=np.zeros(7)
                        X[:,0] -= delta
                        a -= K[0]*delta/task.T**2
                        if k<task.H_MS:
                            Z += .002/task.T*(X+Z)@L.T
                        raw = nominal_M@a+load
                    else:
                        assert not np.any(delta)
                        ym = None
                        if m==4 and k%20==0:
                            stamp=k-20*ctrl.p.delay_frames
                            if stamp in visual:
                                assert enc_idx[k]>=stamp
                                ym = encoder(stamp)-visual[stamp]
                        a = ctrl.step(s,qp,vp,path(s,b),(qr,vr,ar),nominal_M,ym)
                        raw = nominal_M@a+load
                        a = ctrl.commit(raw,np.clip(raw,-LIMIT,LIMIT),load)
                    if m==1 and not TASK_SPACE_MODE:
                        a += np.linalg.solve(nominal_M,np.clip(raw,-LIMIT,LIMIT)-raw)
                U[:,k:k+2] = a[:,None]
                rawlog[:,k:k+2] = raw[:,None]
                act_delta[:,k:k+2] = delta[:,None]
                appq[:,k],appv[:,k],refq[:,k],vref[:,k],forecast_a[:,k] = qp,vp,qr,vr,ar
                control_ms[k] = (perf_counter()-tic)*1000
                sat[k] = np.any(abs(raw)>LIMIT+1e-9)
                tor[:,k:k+2] = np.clip(raw,-LIMIT,LIMIT)[:,None]
                if home_start is None:
                    pp,Jm,_ = fk(qnow)
                    # 开爪估计仅取已收到的视觉数据。连续 51 个采样点通过后，最早 6 s 开爪。
                    sw,cw=sin(omega*s),cos(omega*s)
                    est=fit[0]*sw+fit[1]*cw+fit[2]
                    vest=omega*(fit[0]*cw-fit[1]*sw)
                    re=pp+bias-np.array([px[k]+est,py[k],HEIGHT])
                    ve=Jm@vnow+slip-np.array([vx[k]+vest,vy[k],0])
                    gate[k]=norm(re)<=POS_TOL and norm(ve)<=VEL_TOL and camAge[k]<=200
                    dwell = dwell+2 if gate[k] else 0
                    if dwell>=102 and k>=6000 and np.isinf(rel):
                        rel = s
            else:
                for series in (camAge,refAge,gate):
                    series[k] = series[k-1]
                tor[:,k] = tor[:,k-1]
            # 0 闭合、255 全开。松开仅改变腱驱动目标，物体由接触和重力自由运动。
            fm[k]=255. if s>=rel else 0.
            offset[k]=norm(tcp-obj[:,k])
            gap[k]=obj[2,k]-rail[2,k]
            margin[k]=min(min(q-lb),min(ub-q))
            if k==N-1:break
            u = pre if k<20 else tor[:,k-20]
            applied[:,k] = u
            # 七个电机接收延迟力矩。重力、惯量、关节阻尼、接触摩擦由 MuJoCo 统一积分。
            step(model,data,u,fm[k],joint_friction(v,fr)+external_torque(s,ph[3],stress))
            assert abs(data.time-(k+1)*DT)<1e-8
            grip[k],normal[k],collision[k]=contacts(model,data)
            # 首次开爪后失去双指法向力的时刻单独记录，提前掉落由 offset 和握持检查识别。
            if s>=rel and grip[k]<.05 and np.isinf(detach):detach=s
            Q[:,k+1],V[:,k+1]=data.qpos[:7],data.qvel[:7]
            obj[:,k+1],vel[:,k+1]=data.qpos[9:12],data.qvel[9:12]
            fingers[:,k+1]=data.qpos[7:9]
            finger[k+1]=sum(fingers[:,k+1])
            quat[:,k+1]=data.qpos[12:16]
        mj.mj_forward(model,data)
        grip[-1],normal[-1],collision[-1]=contacts(model,data)
        if display=='gif':
            images=screen[1]
            images[0].save(out,save_all=True,append_images=images[1:],duration=50,loop=0)
    finally:
        resources.close()
    applied[:,-1] = tor[:,-21]
    P,R,speed = (norm(x,axis=0)*1000 for x in (obj-rail,obj-target,vel-rv))
    Jerr = np.rad2deg(norm(Q-ik(target),axis=0))
    j = slice(7000,None)
    support = np.all((abs(normal[j]/(mass*9.81)-1)<=.1)&(grip[j]<=.05)&
                     (norm(obj[:2,j]-rail[:2,j],axis=0)<=.020)&(abs(gap[j])<=.001)&(speed[j]<=10))
    grasp = offset[t<=detach].max()
    ok = (np.isfinite(detach) and support and not np.any(sat|collision) and grasp<=.02
          and obj[2].min()>.05 and margin.min()>=0 and abs(V).max()<=3 and max(normal.max(),grip.max())<=15)
    assert np.isfinite([P,R,Jerr]).all() and np.nanmax(refAge)<=102
    S = dict(stress=int(stress),seed=seed,method=METHODS[m-1],R=np.sqrt(np.mean(R[:6001]**2)),ET=P[6000],
             speedT=speed[6000],post=P[6000:].max(),E8=P[-1],open=rel,detach=detach,support=int(support),
             success=int(ok),camAge=camAge.max(),refAge=np.nanmax(refAge),margin=margin.min(),vmax=abs(V).max(),
             normalMax=normal.max(),gripMax=grip.max(),graspMM=1000*grasp,saturation=int(sat.any()),
             collision=int(collision.any()),ground=int(obj[2].min()<=.05),senderFail=fail,boxTimeout=timeouts,
             project=proj,senderMS=tim.max(),boxMS=boxms.max())
    finger[0]=sum(fingers[:,0])
    if m==2:
        # EP22 直接使用每次 step 记录的系数，包括截止后的有限反馈。
        coeff[:]=np.array([(r['kp'],r['kd']) for r in ctrl.records[:len(gain_time)]]).T
    if not np.isfinite(coeff).all():
        raise ValueError('名义反馈系数记录不完整')
    D.update(gain_time=gain_time,kp_nominal=coeff[0],kd_nominal=coeff[1])
    D.update(wheels=wheels,fingers=fingers,quat=quat,enc_idx=enc_idx,t=t,velocity=vel,railVelocity=rv,q=Q,dq=V,obj=obj,target=target,rail=rail,finger=finger,
             cmd=np.vstack((tor,fm)),P=P,R=R,Jerr=Jerr,speed=speed,normal=normal,grip=grip,gap=gap,gate=gate,
             camAge=camAge,refAge=refAge,prop=prop,U=U,saturation=sat,collision=collision,offset=offset,
             margin=margin,boxms=boxms,sendms=tim,noise=noise)
    D.update(tau_applied=applied,tau_raw=rawlog,delta=act_delta,qplus=appq,vplus=appv,
             qr=refq,vr=vref,ar=forecast_a,timeout_sender=send_timeout,timeout_box=box_timeout,
             control_ms=control_ms,task_ehat=task_ehat,task_edot=task_edot)
    S['failure_reasons'] = [key for key,failed in dict(
        no_detach=not np.isfinite(detach),support=not support,saturation=sat.any(),
        collision=collision.any(),grasp=grasp>.02,ground=obj[2].min()<=.05,
        joint_limit=margin.min()<0,joint_speed=abs(V).max()>3,
        force=max(normal.max(),grip.max())>15).items() if failed]
    assert bool(ok)==(not S['failure_reasons'])
    return D,S,{} if ctrl is None else ctrl.data()


# ── 7. 每组四法复用同一随机输入，先平均偏移再取种子中位数。单次演示不计算统计量。 ──
@lru_cache(None)
def cached_weights(tag):
    return weights()
def trial(job):
    folder,tag,seed,x,m=job[:5]
    display=job[5] if len(job)>5 else "none"
    stress=tag=='disturbed'
    a=generate8(seed)
    if not stress:
        t=a['frames']
        a.update(mass=np.asarray(.12),inertia=M.copy(),friction=np.zeros(7),
                 err=np.zeros_like(a['err']),drop=np.zeros_like(a['drop']),
                 arrivals=t+np.ceil(90+10*np.sin(1.4*np.pi*t/1000+a['ph'][0])).astype(int))
    pars=PARAM[m]
    cfg=PARAM['DCQ']
    task.configure(cfg['pole0'],cfg['box_rad'])
    task.KT=np.array(cfg['KT'],float)
    # 固定模拟通信时间；不把本机绘图或求解耗时当成超时。此模式不验证硬实时性。
    tape=dict(send=np.zeros(400,bool),box=np.zeros(8001,bool))
    d,z,_=place(METHODS.index(m)+1,seed,cached_weights(tag) if m=='DCQ' else None,
                  json.dumps(pars),tape,a,dx_mm=x,stress=stress,display=display,out=folder/f"{tag}_{m}.gif")
    tr=d['tau_applied']
    assert d['fingers'].shape==(2,8001) and d['q'].shape==(7,8001)
    assert np.array_equal(tr[:,20:],d['cmd'][:7,:7981])
    assert np.all(np.diff(d['enc_idx'])>=0)
    assert np.all(abs(tr)<=LIMIT[:,None]+1e-9)
    assert z['open']>=6 and z['detach']>=z['open'] and np.all(d['cmd'][7,:6000]==0)
    assert np.allclose(d['target'][2,[0,3000,6000]],HEIGHT+np.array([.2,.1,0]))
    env=hashlib.sha256(b''.join(v.tobytes() for v in [*a.values(),d['obj'][:,0],d['velocity'][:,0],d['rail'],d['railVelocity'],d['noise']])).hexdigest()
    tv=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(tr,axis=1),axis=0))]
    curves=np.stack([d['P'],d['speed'],np.linalg.norm(tr,axis=0),tv])[:,:6001].copy()
    assert np.isfinite(curves).all()
    np.savez_compressed(folder/'raw'/f'{seed}_{x}_{m}.npz',**{k:d[k] for k in
       ('gain_time','kp_nominal','kd_nominal','t','q','wheels','fingers','quat','obj','velocity','rail','railVelocity','target','tau_raw','tau_applied','gate','finger','normal','grip','saturation','collision','margin','gap','offset','dq','delta','prop','enc_idx','cmd','task_ehat','task_edot')},mass=a['mass'])
    P,V,tau,TV=curves[:,-1]
    match=P<=1000*POS_TOL and V<=1000*VEL_TOL
    row=dict(seed=seed,dx_mm=x,method=m,P6_mm=P,V6_mm_s=V,tau6_Nm=tau,TV6_Nm=TV,
             peak_Nm=curves[2].max(),match=int(match),open_s=z['open'],detach_s=z['detach'],
             support=z['support'],safe_place=z['success'],joint=int(match and z['success']),
             saturation=z['saturation'],fallback=z['senderFail'],failure=','.join(z['failure_reasons']),environment=env)
    for key in ('open','detach'):
        idx=round(z[key]*1000) if np.isfinite(z[key]) else None
        row[key+'_ok']=int(idx is not None and d['P'][idx]<=1000*POS_TOL and d['speed'][idx]<=1000*VEL_TOL)
    row['preopen_low_grip_ms']=int(np.count_nonzero((d['t']<z['open'])&(d['grip']<.05)))
    row['early_contact']=int(np.any(d['normal'][:6000]>0))
    row['overall']=int(row['joint'] and row['open_ok'] and row['detach_ok'])
    return row,curves
def table(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(pool,folder,tag,quick):
    seeds,offsets=([SEED],[DX_MM]) if quick else (SEEDS,DX)
    (folder/'raw').mkdir(parents=True)
    # 将默认值展开，避免以后修改配置导致旧结果被错误解释。
    from . import config
    from .controllers import Settings
    from dataclasses import asdict
    params={m:asdict(Settings(**PARAM[m])) for m in METHODS[1:]}
    params['DCQ']=PARAM['DCQ']
    snapshot=dict(case=tag,seeds=list(seeds),offsets_mm=list(offsets),control_dt=2*DT,
                  horizon=task.T,controllers=params,
                  config={k:v for k,v in vars(config).items() if k.isupper()})
    (folder/'parameters.json').write_text(json.dumps(snapshot,indent=2,default=list),encoding='utf-8')
    jobs=[(folder,tag,s,x,m) for s in seeds for x in offsets for m in METHODS]
    rows=[];tr=[]
    for r,c in pool.map(trial,jobs):
        rows.append(r);tr.append(c)
        if len(rows)%4==0:
            assert len({v['environment'] for v in rows[-4:]})==1
            print(tag,len(rows),[(v['method'],round(v['P6_mm'],3),round(v['V6_mm_s'],3),v['failure']) for v in rows[-4:]],flush=True)
    table(folder/'trials.csv',rows)
    y=np.array(tr).reshape(len(seeds),len(offsets),4,4,6001)
    med=np.median(y.mean(axis=1),axis=0)
    np.savez_compressed(folder/'curves.npz',median=med,t=np.arange(6001)/1000,methods=METHODS)
    summary=[]
    for i,m in enumerate(METHODS):
        a=rows[i::4]
        summary.append(dict(method=m,n=len(a),**{k:sum(v[k] for v in a) for k in ('match','support','safe_place','joint','open_ok','detach_ok','overall','early_contact','saturation','fallback')},
            P6_mm=med[i,0,-1],V6_mm_s=med[i,1,-1],TV6_Nm=med[i,3,-1],maxP6_mm=max(v['P6_mm'] for v in a),maxV6_mm_s=max(v['V6_mm_s'] for v in a)))
    table(folder/'summary.csv',summary)
