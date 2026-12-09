#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  31 15:39:52 2020

@author: apjoy

"""
from pfapack import pfaffian as pf
from importlib import reload
import kitaev_periodic as kp
import kitaev_h as kh
reload(kp)
reload(kh)
import numpy as np
import scipy.linalg as sl
"""Matrix elements calculating functions"""
def read_file(my_file):
    import csv
    csv_filename = my_file
    with open(csv_filename) as f:
        reader = csv.reader(f)
        lst = np.array(list(reader))
    complexify=np.zeros((len(lst),len(lst.T)),dtype=np.complex_)
    for i in range(len(lst)):
        for j in range(len(lst.T)):
            complexify[i][j]=complex(lst[i][j])
    return(complexify)
def index_v(r,dtype = int):
    x,y = r
    return(x+(kp.L1-1)*y)
def dag(A):
    return np.transpose(np.conj(A))
def Overlap(u1,u2,v1,v2,dtype=float):
    Chi = np.transpose(u2+v2)@(u1+v1)/4+np.transpose(u2-v2)@(u1-v1)/4
    Y = np.transpose(u2-v2)@(u1+v1)/4+np.transpose(u2+v2)@(u1-v1)/4
    F = np.linalg.inv(Chi)@Y  #!!check for conjugates when matrix is not real
    return Chi,Y,F,abs(sl.det(np.transpose(Chi)@Chi))**0.25
def Overlap_complex(u1,u2,v1,v2,dtype=float):
    Chi =dag(u2+v2)@(u1+v1)/4+dag(u2-v2)@(u1-v1)/4
    Y = np.transpose(u2-v2)@(u1+v1)/4+np.transpose(u2+v2)@(u1-v1)/4
    F = np.linalg.inv(np.conj(Chi))@np.conj(Y)  #!!check for conjugates when matrix is not real
    return Chi,Y,F,abs(sl.det(np.transpose(Chi)@Chi))**0.25
def Overlap_ref(N1,F1,N2,F2):
    Lambda = np.fliplr(np.identity(len(F1),dtype = int))
    A1 = np.concatenate((-F2,-Lambda),axis=1)
    A2 = np.concatenate((Lambda,Lambda@np.conj(F1)@Lambda),axis=1)
    X = np.concatenate((A1,A2),axis=0)
    #sgn = (-1)**(len(F1)*(len(F1)+1)/2)
    #t_ref = N1*N2*pf.pfaffian(X)
    return X
"<1|2>"
def Overlap2(X1,X2,Y1,Y2):
    Chi = Y2@dag(Y1)+X2@dag(X1)
    Y = Y2@np.transpose(X1)+X2@np.transpose(Y1)
    F = np.linalg.inv(np.conj(Chi))@np.conj(Y)
    return Chi,Y,F,sl.det(dag(Chi)@Chi)**0.25
def BogTrans(U,V):
    X_conj = np.transpose((U+V)/2)   #X* = (Transpose(U+V)/2)
    Y_conj = np.transpose((U-V)/2)
    return X_conj,Y_conj
def pfaff(Fa,Fb,ta,tb):
    from pfaffian import pfaffian as pf
    Lambda = np.fliplr(np.identity(len(Fa),dtype = int))#Fa
    A1 = np.concatenate((-Fb,-Lambda),axis=1)#Fb
    A2 = np.concatenate((Lambda,Lambda@np.conj(Fa)@Lambda),axis=1)#Fa
    A = np.concatenate((A1,A2),axis=0)
    sgn = (-1)**(kp.N_unit*(kp.N_unit+1)/2)
    pf_A = pf(A)
    #A_inv = np.linalg.inv(A)
    tpfab = ta*tb*pf_A
    return tpfab
def S_ab(i,j,u1,v1,F):          
    M = u1@np.transpose(v1) - u1@F@np.transpose(v1)
    return 1j*M[i,j]
def S_aa(i,j,U1,F):
    M = np.identity(len(U1))-U1@np.transpose(F)@np.transpose(U1)
    return M[i,j]
def S_bb(i,j,V1,F):
    M = np.identity(len(V1))+V1@np.transpose(F)@np.transpose(V1)
    return M[i,j]
def two_part(U1,U2,V1,V2):
#    X1,Y1 = np.transpose(U1+V1)/2,np.transpose(U1-V1)/2
#    X2,Y2 = np.transpose(U2+V2)/2,np.transpose(U2-V2)/2
#    Chi = Y2@np.transpose(Y1)+X2@np.transpose(X1)
#    Y = X2@np.transpose(Y1)+Y2@np.transpose(X1)
#    F = np.linalg.inv(Chi)@Y
#    t=abs(sl.det(Chi))**0.5
    Chi,Y,F,t=Overlap(U1,U2,V1,V2)
    M = Y@np.transpose(Chi) + Y@F@np.transpose(Y)
    return t*M
def TGamma_z(v):
    U1,V1 = kp.vison_per([v],[0],[0],[0])[3:]
    U2,V2 = kp.vison_per([v],[v+kp.L1],[v+kp.L1+1],[0])[3:]   
    U3,V3 = kp.vison_per([v],[v+kp.L1+1],[v+1],[0])[3:]
    Chi_a,Y_a,F_a,t_a = Overlap(U1,U2,V1,V2) 
    Chi_b,Y_b,F_b,t_b = Overlap(U1,U3,V1,V3) 
    Tz = t_a*S_ab(v+kp.L1+1,v+kp.L1+1,U1,V1,F_a)+t_b*S_ab(v+kp.L1+1,v+kp.L1+1,U1,V1,F_b)
    return Tz
def TGamma_y(v):
    U1,V1 = kp.vison_per([v],[0],[0],[0])[3:]
    U2,V2 = kp.vison_per([v],[v+kp.L1],[0],[v+2*kp.L1])[3:] 
    U3,V3 = kp.vison_per([v],[v-1+2*kp.L1],[0],[v+kp.L1])[3:]
    Chi_a,Y_a,F_a,t_a = Overlap(U1,U2,V1,V2) 
    Chi_b,Y_b,F_b,t_b = Overlap(U1,U3,V1,V3) 
    Ty = t_a*S_ab(v+kp.L1,v+2*kp.L1,U1,V1,F_a)+t_b*S_ab(v+kp.L1,v+2*kp.L1,U1,V1,F_b)
    return Ty
def TGamma_x(v):
    U1,V1 = kp.vison_per([v],[0],[0],[0])[3:]
    U2,V2 = kp.vison_per([v],[0],[v+2-kp.L1],[v+1])[3:]
    U3,V3 = kp.vison_per([v],[0],[v+1],[v+2])[3:]
    Chi_a,Y_a,F_a,t_a = Overlap(U1,U2,V1,V2) 
    Chi_b,Y_b,F_b,t_b = Overlap(U1,U3,V1,V3) 
    Tx = t_a*S_ab(v+1,v+2,U1,V1,F_a)+t_b*S_ab(v+1,v+2,U1,V1,F_b)
    return Tx
def hop_amplitude_h(v0, bond):
    H1,p1,E1,U1,V1 = kp.vison_per([v0],[0],[0],[0])[0:]
    x0,y0 = kp.position(v0)
    if bond == 'x':
        H,p,E,U,V = kp.vison_per([v0],[0],[kp.index(x0+1,y0-1)],[kp.index(x0+1,y0)])[0:]
        X,Y,M,t = Overlap(U1,U,V1,V)
        s = S_ab(kp.index(x0,y0),kp.index(x0+1,y0),U1,V1,M)
    if bond == 'y':
        H,p,E,U,V = kp.vison_per([v0],[kp.index(x0,y0+1)],[0],[kp.index(x0+1,y0+1)])[0:]
        X,Y,M,t = Overlap(U1,U,V1,V)
        s = S_ab(kp.index(x0+1,y0),kp.index(x0+1,y0+1),U1,V1,M)
    if bond == 'z':
        H,p,E,U,V  = kp.vison_per([v0],[kp.index(x0,y0)],[kp.index(x0+1,y0-1)],[0])[0:]
        X,Y,M,t = Overlap(U1,U,V1,V)
        s = S_ab(kp.index(x0+1,y0),kp.index(x0+1,y0),U1,V1,M)
    print(p,p1)
    t_hop = t*(s-1j)
    return t,t_hop
def hop_amplitudeNA_h(v0, bond):
    H1,T1,p1,E1,U1,V1 = kh.vison_per([v0],[0],[0],[0])[0:]
    x0,y0 = kp.position(v0)
    if bond == 'x':
        H,T,p,E,U,V = kh.vison_per([v0],[0],[kp.index(x0+1,y0-1)],[kp.index(x0+1,y0)])[0:]
        Chi,Y,M,t = Overlap2(U1,U,V1,V)
        s = S_ab2(kp.index(x0,y0),kp.index(x0+1,y0),U1,V1,M)
    if bond == 'y':
        H,T,p,E,U,V = kh.vison_per([v0],[kp.index(x0,y0+1)],[0],[kp.index(x0+1,y0+1)])[0:]
        Chi,Y,M,t = Overlap2(U1,U,V1,V)
        s = S_ab2(kp.index(x0+1,y0),kp.index(x0+1,y0+1),U1,V1,M)
    if bond == 'z':
        H,T,p,E,U,V  = kh.vison_per([v0],[kp.index(x0,y0)],[kp.index(x0+1,y0-1)],[0])[0:]
        Chi,Y,M,t = Overlap2(U1,U,V1,V)
        s = S_ab2(kp.index(x0+1,y0),kp.index(x0+1,y0),U1,V1,M)
    print(p,p1)
    t_hop = t*(s-1j)
    return t,t_hop
def hop_amplitude_gamma(v0,bond):
    x0,y0 = kp.position(v0)
    flips=[]
    """To preserve reflection symmetry along the gauge string"""
    for i in range(y0+1):
        flips.append(kp.index(-1,i))
    """"""
    H1,p1,E1,U1,V1 = kp.vison_per([v0],[0],[0],[0])[0:]
    if bond == 'x':
        H,p,E,U,V = kp.vison_per([v0],[0],[kp.index(x0+1,y0)],[kp.index(x0+2,y0)])[0:]
        X,Y,M,t = Overlap(U1,U,V1,V)
        s = S_ab(kp.index(x0+1,y0),kp.index(x0+2,y0),U1,V1,M)
    if bond == 'y':
        H,p,E,U,V = kp.vison_per([v0],[kp.index(x0,y0+1)],[0],[kp.index(x0,y0+2)])[0:]
        X,Y,M,t = Overlap(U1,U,V1,V)
        s = S_ab(kp.index(x0,y0+1),kp.index(x0,y0+2),U1,V1,M)
    if bond == 'z':
    #   H,p,E,U,V  = kp.vison_per([v0],[kp.index(x0,y0)],[kp.index(x0,y0-1)],[0])[0:]
        H,p,E,U,V  = kp.vison_per([v0],[kp.index(x0,y0)],[kp.index(x0,y0-1)],[0])[0:]
        X,Y,M,t = Overlap(U1,U,V1,V)
        s = S_ab(kp.index(x0,y0),kp.index(x0,y0),U1,V1,M)
    print(p,p1)
    t_hop_fm = t*(-1j*s-1)
    t_hop_afm = t*(1j*s-1)
    return t_hop_fm, t_hop_afm
def hop_amplitude_gammaNA(v0,bond):
    x0,y0 = kp.position(v0)
    flips=[]
#    """To preserve reflection symmetry along the gauge string"""
#    for i in range(y0+1):
#        flips.append(kp.index(-1,i))
#    """"""
    H1,T1,p1,E1,U1,V1 = kh.vison_per([v0],[0],[0],[0])[0:]
    if bond == 'x':
        H,T,p,E,U,V = kh.vison_per([v0],[0],[kp.index(x0+1,y0)],[kp.index(x0+2,y0)])[0:]
        Chi,Y,M,t = Overlap2(U1,U,V1,V)
        s = S_ab2(kp.index(x0+1,y0),kp.index(x0+2,y0),U1,V1,M)
    if bond == 'y':
        H,T,p,E,U,V = kh.vison_per([v0],[kp.index(x0,y0+1)],[0],[kp.index(x0,y0+2)])[0:]
        Chi,Y,M,t = Overlap2(U1,U,V1,V)
        s = S_ab2(kp.index(x0,y0+1),kp.index(x0,y0+2),U1,V1,M)
    if bond == 'z':
    #   H,p,E,U,V  = kp.vison_per([v0],[kp.index(x0,y0)],[kp.index(x0,y0-1)],[0])[0:]
        H,T,p,E,U,V  = kh.vison_per([v0],[kp.index(x0,y0)],[kp.index(x0,y0-1)],[0])[0:]
        Chi,Y,M,t = Overlap2(U1,U,V1,V)
        s = S_ab2(kp.index(x0,y0),kp.index(x0,y0),U1,V1,M)
    print(p,p1)
    t_hop_fm = t*(s-1)
    t_hop_afm = t*(s+1)
    return t_hop_fm, t_hop_afm
def four_corr(i,l1,l2,U1,U2,V1,V2):
    X1,Y1 = np.transpose(U1+V1)/2,np.transpose(U1-V1)/2
    X2,Y2 = np.transpose(U2+V2)/2,np.transpose(U2-V2)/2
    Chi = Y2@np.transpose(Y1)+X2@np.transpose(X1)
    Y = X2@np.transpose(Y1)+Y2@np.transpose(X1)
    F = np.linalg.inv(Chi)@Y
    #t=abs(sl.det(Chi))**0.5
    G_2 = Y@np.transpose(Chi) + Y@F@np.transpose(Y)
    g1 = (Chi@X2)[l1,i]*(Chi@Y2)[l2,i]-(Chi@Y2)[l1,i]*(Chi@X2)[l2,i]+(dag(Y2)@dag(Y2))[i,i]*(Y@np.transpose(Chi))[l1,l2] 
    g2 = ((Y@np.transpose(Chi))[l1,l2]*(np.transpose(Chi)@F@Y2)[i,i] + (Y@F@X2)[l1,i]*(Chi@Y2)[l2,i] 
            +(Y@np.transpose(F)@Y2)[l1,i]*(Chi@X2)[l2,i]+(Chi@X2)[l1,i]*(Y@F@Y2)[l2,i]-(Chi@Y2)[l1,i]*(Y@F@X2)[l2,i] 
            -(Y@F@np.transpose(Y))[l1,l2]*(np.transpose(Y2)@np.conjugate(Y2))[i,i] )
    return (-1j*G_2[l1,l2]+2*1j*g1+2*1j*g2)
    
def odd_overlap(l,i,U,Chi):
    ''''c_l b^\dagger_i'''
    Chi_dag_inv = np.linalg.inv(dag(Chi))
    O = Chi_dag_inv@np.transpose(U)
#    for n in range(kp.N_unit):
#        o_i += u[n][l]*Chi_dag_inv[i,n]
    return O,O[i,l]
def odd_overlapNA_aLeft(l,i,X,Y,F):
    ''''c_l b^\dagger_i, X and Y are the from state on the right side'''
    O = 1j*(Y.T+X.T)+1j*dag(X+Y)@dag(F)
    return O,O[l,i]
def odd_overlapNA_bLeft(l,i,X,Y,F):
    ''''c_l b^\dagger_i, X and Y are the from state on the right side'''
    O = 1j*(Y.T-X.T)+1j*dag(X-Y)@dag(F)
    return O,O[l,i]
def odd_overlapNA_a(l,i,X,Y,Chi):
    ''''c_l b^\dagger_i'''
    Chi_dag_inv = np.linalg.inv(dag(Chi))
    O = Chi_dag_inv@(X+Y)
#    for n in range(kp.N_unit):
#        o_i += u[n][l]*Chi_dag_inv[i,n]
    return O,O[i,l]
def odd_overlapNA_b(l,i,X,Y,Chi):
    ''''-i c_l b^\dagger_i'''
    Chi_dag_inv = np.linalg.inv(dag(Chi))
    O = Chi_dag_inv@(X-Y)
#    for n in range(kp.N_unit):
#        o_i += u[n][l]*Chi_dag_inv[i,n]
    return O,O[i,l]
def S_ab2(i,j,X1,Y1,F):
    M = X1.T@np.conj(X1)+X1.T@F@Y1-X1.T@np.conj(Y1)-X1.T@F@X1+Y1.T@np.conj(X1)+Y1.T@F@Y1-Y1.T@np.conj(Y1)-Y1.T@F@X1
    return M[i,j]
def odd_odd_overlap(m,n,Chi,Y,F):
    "a_m b^\dagger_n"
    A = Chi-Y@F
    return A[m,n]
def two_part_overlap(m,n,Chi,Y,F):
    "b^\dagger_m b^\dagger_n"
    M = Y@Chi.T+Y@F@Y.T
    return(M[m,n])
def odd_odd_refvacuum(X1,Y1,F1,X2,Y2,F2,l):
    "<2|b_l a_l^dagger|1>"
    term1 = X1@dag(X2)
    term2 = np.conj(Y2)@np.conj(F2)@(X1.T)
    term3 = Y1@F1@dag(X2)
    term4 = -sum(np.diagonal(dag(F2)@F1))/2
    return term1[l,l]+term2[l,l]+term3[l,l]+term4
def four_body_me(X,i,j,k,l):
    "<0|d'_i d'_j d'_k d'_l|1>"
    #take i,j,k,l as 1,2,3,4
    X_I=np.zeros([4,4])
    index_map=np.array([[i,1],[j,2],[k,3],[l,4]])
    for m in range(4):
        for n in range(4):
            X_I[n][m]=X[index_map[n][0]][index_map[m][0]]
    return X_I
            