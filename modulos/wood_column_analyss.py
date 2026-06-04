from __future__ import annotations
from math import pi, sqrt
import pandas as pd


def propriedades_pilar_madeira_nbr7190(geo: dict) -> dict:
    caso = geo["caso"].upper()
    b = geo["b"]
    h = geo["h"]
    lx = geo["lx"]
    ly = geo["ly"]
    k_ex = geo.get("k_ex", 1.0)
    k_ey = geo.get("k_ey", 1.0)
    k_m = geo.get("k_m", 0.7)

    # calcula os comprimentos de flambagem em x e y
    l0x = k_ex * lx
    l0y = k_ey * ly

    # caso A: seção simples retangular maciça
    if caso == "A":
        n = 1
        a = 0.0
        l1 = 0.0
        eta = 0.0

        # área
        area = b * h

        # inércia da seção simples
        i_x = b * h**3 / 12
        i_y = h * b**3 / 12

        # módulos resistentes
        w_x = 2 * i_x / h
        w_y = 2 * i_y / b

        # esbeltez geométrica em x e y
        lambda_x = l0x / sqrt(i_x / area)
        lambda_y = l0y / sqrt(i_y / area)

    # caso B: seção composta com 2 elementos
    elif caso == "B":
        n = 2

        # distância entre faces internas das peças (gap)
        a = geo.get("a", b)

        # distância entre espaçadores
        l1 = geo.get("l1", ly / 3)

        # coeficiente eta para longa duração
        eta = geo.get("eta", 4.0)

        # área total da seção composta
        area = 2 * b * h

        # inércia em x
        i_x = 2 * b * h**3 / 12

        # módulo resistente em x
        w_x = 2 * i_x / h

        # esbeltez geométrica em x
        lambda_x = l0x / sqrt(i_x / area)

        # inércia em y
        i_y = h * ((2 * b + a) ** 3 - a**3) / 12

        # [CORRIGIDO] módulo resistente em y
        # y_max = (2b + a) / 2  (distância da fibra extrema ao centroide)
        w_y = i_y / ((2 * b + a) / 2)

        # [CORRIGIDO] esbeltez base em y usa l0y (comprimento de flambagem efetivo)
        lambda_base_y = l0y * sqrt(area / i_y)

        # esbeltez local entre espaçadores
        lambda_1 = sqrt(12) * l1 / b

        # esbeltez equivalente em y para seção composta
        lambda_y = sqrt(lambda_base_y**2 + (n * eta) / 2 * lambda_1**2)

    # caso C: seção composta com 3 elementos
    elif caso == "C":
        n = 3

        # distância entre faces internas das peças (gap entre peça central e externas)
        a = geo.get("a", 2 * b)

        # distância entre espaçadores
        l1 = geo.get("l1", ly / 3)

        # coeficiente eta para longa duração
        eta = geo.get("eta", 4.0)

        # área total da seção composta
        area = 3 * b * h

        # inércia em x
        i_x = 3 * b * h**3 / 12

        # módulo resistente em x
        w_x = 2 * i_x / h

        # esbeltez geométrica em x
        lambda_x = l0x / sqrt(i_x / area)

        # inércia em y
        i_y = h * ((3 * b + 2 * a) ** 3 - (b + 2 * a) ** 3 + b**3) / 12

        # [CORRIGIDO] módulo resistente em y
        # y_max = (3b + 2a) / 2  (distância da fibra extrema ao centroide)
        w_y = i_y / ((3 * b + 2 * a) / 2)

        # [CORRIGIDO] esbeltez base em y usa l0y (comprimento de flambagem efetivo)
        lambda_base_y = l0y * sqrt(area / i_y)

        # esbeltez local entre espaçadores
        lambda_1 = sqrt(12) * l1 / b

        # esbeltez equivalente em y para seção composta
        lambda_y = sqrt(lambda_base_y**2 + (n * eta) / 2 * lambda_1**2)

    else:
        raise ValueError("geo['caso'] deve ser 'A', 'B' ou 'C'.")

    return {
        "caso": caso,
        "n": n,
        "b [cm]": b,
        "h [cm]": h,
        "lx [cm]": lx,
        "ly [cm]": ly,
        "k_ex": k_ex,
        "k_ey": k_ey,
        "k_m": k_m,
        "a [cm]": a,
        "l1 [cm]": l1,
        "eta": eta,
        "l0x [cm]": l0x,
        "l0y [cm]": l0y,
        "area [cm2]": area,
        "i_x [cm4]": i_x,
        "i_y [cm4]": i_y,
        "w_x [cm3]": w_x,
        "w_y [cm3]": w_y,
        "lambda_x [-]": lambda_x,
        "lambda_y [-]": lambda_y,
    }


def checagem_flexocompressao_pilar_nbr7190(
    area: float,
    w_x: float,
    w_y: float,
    lambda_x: float,
    lambda_y: float,
    n_cd: float,
    m_xd: float,
    m_yd: float,
    fc0k: float,
    ec0m: float,
    gamma_w: float,
    kmod1: float,
    kmod2: float,
    beta_c: float = 0.2,
    k_m: float = 0.7,
    f_mk: float | None = None,
) -> dict:
    # se não for fornecida resistência característica à flexão,
    # adota-se a mesma da compressão, como no script simplificado
    if f_mk is None:
        f_mk = fc0k

    # resistência de cálculo à compressão paralela às fibras
    fc0d = kmod1 * kmod2 * fc0k / gamma_w

    # resistência de cálculo à flexão
    fmd = kmod1 * kmod2 * f_mk / gamma_w

    # módulo reduzido usado na esbeltez relativa
    ec005 = 0.7 * ec0m

    # tensão normal média devido à força normal
    sigma_n = n_cd / area

    # tensão normal devido ao momento fletor em x e y
    sigma_mx = m_xd / w_x
    sigma_my = m_yd / w_y

    # graus de utilização isolados
    g_compressao = sigma_n / fc0d
    g_flexao_x = sigma_mx / fmd
    g_flexao_y = sigma_my / fmd

    # esbeltez relativa em x e y
    lambda_rel_x = lambda_x / pi * sqrt(fc0k / ec005)
    lambda_rel_y = lambda_y / pi * sqrt(fc0k / ec005)

    resultado = {
        "fc0d [kN/cm2]": fc0d,
        "fmd [kN/cm2]": fmd,
        "ec005 [kN/cm2]": ec005,
        "sigma_n [kN/cm2]": sigma_n,
        "sigma_mx [kN/cm2]": sigma_mx,
        "sigma_my [kN/cm2]": sigma_my,
        "g_compressao [-]": g_compressao,
        "g_flexao_x [-]": g_flexao_x,
        "g_flexao_y [-]": g_flexao_y,
        "analise_compressao": "ok" if g_compressao <= 1 else "não ok",
        "analise_flexao_x": "ok" if g_flexao_x <= 1 else "não ok",
        "analise_flexao_y": "ok" if g_flexao_y <= 1 else "não ok",
        "lambda_rel_x [-]": lambda_rel_x,
        "lambda_rel_y [-]": lambda_rel_y,
        "tipo_verificacao": None,
        "ver1 [-]": None,
        "ver2 [-]": None,
        "ver3 [-]": None,
        "ver4 [-]": None,
        "kx [-]": None,
        "ky [-]": None,
        "kcx [-]": None,
        "kcy [-]": None,
        "g_compressao_estabilidade_x [-]": None,
        "g_compressao_estabilidade_y [-]": None,
        "analise_comp_estabilidade_x": None,
        "analise_comp_estabilidade_y": None,
        "g_utilizacao [-]": None,
        "analise": None,
    }

    # se a esbeltez relativa for maior que 0,3 entra na verificação de estabilidade
    if (lambda_rel_x > 0.3) or (lambda_rel_y > 0.3):
        # coeficientes auxiliares da norma
        kx = 0.5 * (1 + beta_c * (lambda_rel_x - 0.3) + lambda_rel_x**2)
        ky = 0.5 * (1 + beta_c * (lambda_rel_y - 0.3) + lambda_rel_y**2)

        # coeficientes redutores de estabilidade
        kcx = 1 / (kx + sqrt(kx**2 - lambda_rel_x**2))
        kcy = 1 / (ky + sqrt(ky**2 - lambda_rel_y**2))

        # graus de utilização da compressão considerando estabilidade
        g_comp_est_x = sigma_n / (kcx * fc0d)
        g_comp_est_y = sigma_n / (kcy * fc0d)

        # inequações da verificação com estabilidade
        ver1 = g_comp_est_x + g_flexao_x + k_m * g_flexao_y
        ver2 = g_comp_est_y + k_m * g_flexao_x + g_flexao_y

        # grau de utilização governante
        g_utilizacao = max(ver1, ver2)

        resultado.update(
            {
                "tipo_verificacao": "estabilidade",
                "ver1 [-]": ver1,
                "ver2 [-]": ver2,
                "kx [-]": kx,
                "ky [-]": ky,
                "kcx [-]": kcx,
                "kcy [-]": kcy,
                "g_compressao_estabilidade_x [-]": g_comp_est_x,
                "g_compressao_estabilidade_y [-]": g_comp_est_y,
                "analise_comp_estabilidade_x": "ok" if g_comp_est_x <= 1 else "não ok",
                "analise_comp_estabilidade_y": "ok" if g_comp_est_y <= 1 else "não ok",
                "g_utilizacao [-]": g_utilizacao,
                "analise": "ok" if (ver1 <= 1 and ver2 <= 1) else "não ok",
            }
        )

    # verificação de flexo-compressão sem instabilidade 6.3.7
    else:
        ver3 = g_compressao**2 + g_flexao_x + k_m * g_flexao_y
        ver4 = g_compressao**2 + k_m * g_flexao_x + g_flexao_y

        # grau de utilização governante
        g_utilizacao = max(ver3, ver4)

        resultado.update(
            {
                "tipo_verificacao": "flexo-compressão",
                "ver3 [-]": ver3,
                "ver4 [-]": ver4,
                "g_utilizacao [-]": g_utilizacao,
                "analise": "ok" if (ver3 <= 1 and ver4 <= 1) else "não ok",
            }
        )

    return resultado


def checagem_completa_pilar_madeira_flexocompressao(
    geo: dict,
    n_cd: float,
    m_xd: float,
    m_yd: float,
    kmod1: float,
    kmod2: float,
    gamma_w: float,
    fc0k: float,
    ec0m: float,
    beta_c: float = 0.2,
    f_mk: float | None = None,
) -> tuple[dict, dict]:
    # etapa 1: calcula todas as propriedades geométricas da seção
    props = propriedades_pilar_madeira_nbr7190(geo)

    # etapa 2: faz a verificação resistente do pilar
    res = checagem_flexocompressao_pilar_nbr7190(
        area=props["area [cm2]"],
        w_x=props["w_x [cm3]"],
        w_y=props["w_y [cm3]"],
        lambda_x=props["lambda_x [-]"],
        lambda_y=props["lambda_y [-]"],
        n_cd=n_cd,
        m_xd=m_xd,
        m_yd=m_yd,
        fc0k=fc0k,
        ec0m=ec0m,
        gamma_w=gamma_w,
        kmod1=kmod1,
        kmod2=kmod2,
        beta_c=beta_c,
        k_m=props["k_m"],
        f_mk=f_mk,
    )

    # etapa 3: monta o relatório consolidado
    relat = {
        "caso": props["caso"],
        "n_elementos": props["n"],
        "b [cm]": props["b [cm]"],
        "h [cm]": props["h [cm]"],
        "lx [cm]": props["lx [cm]"],
        "ly [cm]": props["ly [cm]"],
        "l0x [cm]": props["l0x [cm]"],
        "l0y [cm]": props["l0y [cm]"],
        "area [cm2]": props["area [cm2]"],
        "i_x [cm4]": props["i_x [cm4]"],
        "i_y [cm4]": props["i_y [cm4]"],
        "w_x [cm3]": props["w_x [cm3]"],
        "w_y [cm3]": props["w_y [cm3]"],
        "lambda_x [-]": props["lambda_x [-]"],
        "lambda_y [-]": props["lambda_y [-]"],
        "k_m": props["k_m"],
        "fc0k [kN/cm2]": fc0k,
        "f_mk [kN/cm2]": fc0k if f_mk is None else f_mk,
        "ec0m [kN/cm2]": ec0m,
        "gamma_w": gamma_w,
        "kmod1": kmod1,
        "kmod2": kmod2,
        "kmod": kmod1 * kmod2,
        "fc0d [kN/cm2]": res["fc0d [kN/cm2]"],
        "fmd [kN/cm2]": res["fmd [kN/cm2]"],
        "ec005 [kN/cm2]": res["ec005 [kN/cm2]"],
        "n_cd [kN]": n_cd,
        "m_xd [kN.cm]": m_xd,
        "m_yd [kN.cm]": m_yd,
        "sigma_n [kN/cm2]": res["sigma_n [kN/cm2]"],
        "sigma_mx [kN/cm2]": res["sigma_mx [kN/cm2]"],
        "sigma_my [kN/cm2]": res["sigma_my [kN/cm2]"],
        "g_compressao [-]": res["g_compressao [-]"],
        "g_flexao_x [-]": res["g_flexao_x [-]"],
        "g_flexao_y [-]": res["g_flexao_y [-]"],
        "analise_compressao": res["analise_compressao"],
        "analise_flexao_x": res["analise_flexao_x"],
        "analise_flexao_y": res["analise_flexao_y"],
        "lambda_rel_x [-]": res["lambda_rel_x [-]"],
        "lambda_rel_y [-]": res["lambda_rel_y [-]"],
        "tipo_verificacao": res["tipo_verificacao"],
        "g_utilizacao [-]": res["g_utilizacao [-]"],
        "analise": res["analise"],
    }

    # etapa 4: adiciona ao relatório as variáveis específicas
    # do tipo de verificação que governou
    if res["tipo_verificacao"] == "estabilidade":
        relat.update(
            {
                "kx [-]": res["kx [-]"],
                "ky [-]": res["ky [-]"],
                "kcx [-]": res["kcx [-]"],
                "kcy [-]": res["kcy [-]"],
                "g_compressao_estabilidade_x [-]": res["g_compressao_estabilidade_x [-]"],
                "g_compressao_estabilidade_y [-]": res["g_compressao_estabilidade_y [-]"],
                "analise_comp_estabilidade_x": res["analise_comp_estabilidade_x"],
                "analise_comp_estabilidade_y": res["analise_comp_estabilidade_y"],
                "ver1 [-]": res["ver1 [-]"],
                "ver2 [-]": res["ver2 [-]"],
            }
        )
    else:
        relat.update(
            {
                "ver3 [-]": res["ver3 [-]"],
                "ver4 [-]": res["ver4 [-]"],
            }
        )

    return res, relat
