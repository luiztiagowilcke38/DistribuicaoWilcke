import numpy as np
from scipy.stats import rv_continuous
from scipy.special import gamma, gammainc, gammaincc
import warnings

class WilckeGen(rv_continuous):
    """
    Distribuição de Wilcke: Uma distribuição de probabilidade de cauda pesada
    projetada para modelar crescimento complexo em sistemas urbanos, galácticos
    e financeiros.
    
    A distribuição é definida por três parâmetros:
    - alpha (s): Parâmetro de cauda (tail index). Quanto menor, mais pesada a cauda (decai mais devagar).
    - beta (scale): Parâmetro de escala. Define a ordem de grandeza típica do sistema.
    - gamma (g): Parâmetro de forma (shape) para o comportamento em x -> 0 (barreira de entrada).
    
    PDF(x) = (gamma * beta^alpha / Gamma(alpha/gamma)) * x^(-alpha-1) * exp(-(beta/x)^gamma)
    """
    
    def _argcheck(self, alpha, gamma_param):
        return (alpha > 0) & (gamma_param > 0)

    def _pdf(self, x, alpha, gamma_param):
        # x já vem normalizado por 'scale' (que é o nosso beta) se usarmos a infraestrutura do scipy corretamente
        # Se x_real = x_norm * scale + loc, e loc=0, scale=beta:
        # entao x_norm = x_real / beta
        # A PDF do scipy é pdf_norm(x_norm) / scale.
        
        # Vamos definir a PDF padrão para scale=1 (beta=1).
        # PDF(y) = (gamma / Gamma(alpha/gamma)) * y^(-alpha-1) * exp(-y^(-gamma))
        # onde y = x / beta
        
        # Nota: alpha é 's', gamma_param é 'g' para evitar conflito com a função gamma
        
        # Proteção contra x <= 0, embora rv_continuous geralmente cuide do suporte 'a'
        return np.where(x > 0, 
                        (gamma_param / gamma(alpha / gamma_param)) * np.power(x, -alpha - 1) * np.exp(-np.power(x, -gamma_param)),
                        0.0)

    def _cdf(self, x, alpha, gamma_param):
        # CDF(y) = Integral_-inf^y PDF(t) dt
        # Substituindo u = t^(-gamma) -> du = -gamma * t^(-gamma-1) dt
        # Chegamos na Função Gama Incompleta Regularizada Superior: Q(a, z) = gammaincc(a, z)
        # Especificamente: CDF(y) = Q(alpha/gamma, y^(-gamma)) = gammaincc(alpha/gamma, y^(-gamma))
        
        # gammaincc é a regularized upper incomplete gamma function (1 - P(a,x))
        return gammaincc(alpha / gamma_param, np.power(x, -gamma_param))

    def _ppf(self, q, alpha, gamma_param):
        # Inversa da CDF
        # q = gammaincc(alpha/gamma, y^(-gamma))
        # y^(-gamma) = gammaincc_inv(alpha/gamma, q)
        # y = (gammaincc_inv(alpha/gamma, q)) ^ (-1/gamma)
        
        # Como scipy não tem 'gammaincc_inv' (tem gammaincinv para a lower e gammainccinv para upper)
        # verify scipy docs: gammainccinv(a, y) returns x such that gammaincc(a, x) = y
        
        val = np.power(self.special_gammainccinv(alpha / gamma_param, q), -1.0 / gamma_param)
        return val

    def special_gammainccinv(self, a, y):
        from scipy.special import gammainccinv
        return gammainccinv(a, y)

    def _stats(self, alpha, gamma_param):
        # Média, Variância, Skew, Kurtosis
        # E[X^n] = beta^n * Gamma((alpha-n)/gamma) / Gamma(alpha/gamma)
        # Só existem se n < alpha
        
        # Média (n=1)
        if alpha > 1:
            mu = gamma((alpha - 1) / gamma_param) / gamma(alpha / gamma_param)
        else:
            mu = np.inf
            
        # Variância (Precisa E[X^2])
        if alpha > 2:
            m2 = gamma((alpha - 2) / gamma_param) / gamma(alpha / gamma_param)
            var = m2 - mu*mu
        else:
            var = np.inf
            
        # Skew e Kurtosis deixaremos como None (padrão) ou calculados genericamente se alpha > 3, 4
        return mu, var, None, None

wilcke = WilckeGen(a=0.0, name='wilcke')
