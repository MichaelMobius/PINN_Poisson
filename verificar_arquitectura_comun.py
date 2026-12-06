"""Verificación independiente de la construcción de arquitectura común.

Para m=1 construye matrices densas de una MLP convencional
sigma(z)=z**2 (sin conexiones de salto), fija todos sus pesos ocultos,
y cambia exclusivamente la capa final para representar los 16 elementos
de la base psi*x**i*y**j y combinaciones arbitrarias.

No es una prueba matemática: la prueba analítica está en el Capítulo III.
"""
import numpy as np


def build_network(m=1):
    D = 4*m-1
    N = (D+1)**2
    W = 4*N+8
    layers = []
    regs = {}

    # Fila de preactivación (coeficientes en la entrada anterior, sesgo).
    def layer(preacts, dim):
        assert len(preacts) <= W
        M = np.zeros((W, dim)); b = np.zeros(W)
        for row, (w, bias) in enumerate(preacts):
            M[row, :len(w)] = w
            b[row] = bias
        layers.append((M,b))

    # Primera capa: codificaciones de 1, x e y.
    init = [([0,0],2),([0,0],0),([1,0],1),([1,0],-1),([0,1],1),([0,1],-1)]
    layer(init, 2)
    regs = {'one':(0,1),'x':(2,3),'y':(4,5)}

    def decoded(name):
        coeff=np.zeros(W)
        i,j=regs[name]
        coeff[i]=.25; coeff[j]=-.25
        return coeff

    def carried():
        rows=[]; out={}
        for key in regs:
            v=decoded(key)
            out[key]=(len(rows),len(rows)+1)
            rows.append((v,1))
            rows.append((v,-1))
        return rows,out

    def multiply(name, left, right):
        nonlocal regs
        a=decoded(left); b=decoded(right)
        rows,nregs=carried()
        Ai=len(rows); Bi=Ai+1
        rows += [(a+b,0),(a-b,0)]
        layer(rows,W)
        regs=nregs
        rows,nregs=carried()
        delta=np.zeros(W); delta[Ai]=.25; delta[Bi]=-.25
        nregs[name]=(len(rows),len(rows)+1)
        rows += [(delta,1),(delta,-1)]
        layer(rows,W)
        regs=nregs

    base={(0,0):'one',(1,0):'x',(0,1):'y'}
    for i in range(D+1):
        for j in range(D+1):
            if (i,j) in base: continue
            if i > 0:
                left=base[(i-1,j)]; right='x'
            else:
                left=base[(0,j-1)]; right='y'
            key=f'm{i}_{j}'
            multiply(key,left,right)
            base[(i,j)]=key

    # psi = 1 - x^2 - y^2 + x^2 y^2
    psicoeff=decoded('one')-decoded(base[(2,0)])-decoded(base[(0,2)])+decoded(base[(2,2)])
    rows,nregs=carried()
    nregs['psi']=(len(rows),len(rows)+1)
    rows += [(psicoeff,1),(psicoeff,-1)]
    layer(rows,W)
    regs=nregs

    outputs=[]
    for i in range(D+1):
        for j in range(D+1):
            name=f'phi{i}_{j}'
            multiply(name,'psi',base[(i,j)])
            outputs.append((i,j,regs[name]))

    assert max(M.shape[0] for M,b in layers) <= W
    assert len(layers) <= 4*N+2
    return layers,outputs,W


def predict(layers, outputs, coefficients, x, y):
    h=np.array([x,y],dtype=float)
    for A,b in layers:
        h=(A@h +b)**2
    return sum(coefficients[i,j]*(h[p]-h[q])/4 for i,j,(p,q) in outputs)


def test(m=1):
    layers, outputs, width=build_network(m)
    D=4*m-1
    rng=np.random.default_rng(20261107)
    coeff=rng.uniform(-.5,.5,size=(D+1,D+1))
    max_error=0
    for _ in range(12):
        x,y=rng.uniform(-.75,.75,size=2)
        actual=predict(layers,outputs,coeff,x,y)
        expected=(1-x*x)*(1-y*y)*sum(coeff[i,j]*(x**i)*(y**j)
             for i in range(D+1) for j in range(D+1))
        max_error=max(max_error,abs(actual-expected))
    print(f'm={m}; monomios={(D+1)**2}; capas={len(layers)}; ancho={width}; error_max={max_error:.3e}')
    assert max_error<1e-9

if __name__=='__main__':
    test(1)
