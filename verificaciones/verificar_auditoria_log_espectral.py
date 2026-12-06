"""Comprobaciones reproducibles de constantes de las secciones 3.7 y 3.15.

No constituye prueba formal de los argumentos funcionales.
"""
from math import log, sqrt, pi, isclose

M = (1521, 5476, 11881)

for m in M:
    s = sqrt(27 * log(m) / m)
    rho = sqrt(2) * s
    C = 81 * pi * log(m) / 2
    a = 2 * sqrt(6) / (9 * pi * sqrt(m * log(m)))
    assert isclose(C * a, 3 * rho, rel_tol=2e-15)
    term_source = 3 * rho * 16 * pi**4
    print(f"m={m:5d}: s_m={s:.10f}; rho={rho:.10f}; "
          f"3rho={3*rho:.7f}; a={a:.8f}; termino_fuente>={term_source:.5f}")

F = lambda x: x - 54 * log(x)
assert F(309) < 0 < F(310)
print("m=310: primera malla entera con 54 log(m) <= m tras m=309")

N=100
S=sum(1.0 / (j*j + k*k)**2 for j in range(1,N+1) for k in range(1,N+1))
assert S < 0.424317
C_upper = (4/pi**2) * sqrt(0.424317 + 1/N**2)
assert C_upper < 0.26404
print(f"S_100={S:.12f}; S <= S_100 + 1/100^2; "
      f"C_cuadrado < {C_upper:.10f} < 0.26404")
print("Todas las comprobaciones numéricas terminaron correctamente")
