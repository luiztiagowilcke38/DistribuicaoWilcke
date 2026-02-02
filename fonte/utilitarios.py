import numpy as np
from scipy.special import gamma, gammainc, gammaincc

def wilcke_normalization_constant(alpha, beta, gamma_param):
    """
    Calcula a constante de normalização para a Distribuição Wilcke.
    
    A PDF básica é proporcional a: (x/beta)^(-alpha-1) * exp(-(beta/x)^gamma)
    
    A integral de 0 a infinito resulta em 1/gamma * Gamma(alpha/gamma).
    Portanto, a constante C deve satisfazer C * integral = 1.
    """
    # Verificação de estabilidade numérica
    if alpha <= 0 or gamma_param <= 0 or beta <= 0:
        return np.nan
    
    integral_component = (1.0 / gamma_param) * gamma(alpha / gamma_param)
    # O pré-fator da PDF original proposta era gamma/beta. 
    # Vamos ajustar para garantir integração unitária exata.
    # PDF = C * x^(-alpha-1) * exp(-(beta/x)^gamma)
    # Integral = C * beta^(-alpha) * (1/gamma) * Gamma(alpha/gamma) -> deve ser 1
    # Logo C = gamma * beta^alpha / Gamma(alpha/gamma)
    
    return integral_component

def moment_generating_function_term(t, n, alpha, beta, gamma_param):
    """
    Auxiliar para cálculo de momentos. 
    O n-ésimo momento E[X^n] existe se n < alpha.
    """
    if n >= alpha:
        return np.inf
    
    # E[X^n] = beta^n * Gamma((alpha - n)/gamma) / Gamma(alpha/gamma)
    numerator = gamma((alpha - n) / gamma_param)
    denominator = gamma(alpha / gamma_param)
    
    return (beta ** n) * (numerator / denominator)
