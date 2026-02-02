import numpy as np
from ..nucleo import wilcke

class SimulacaoMercado:
    """
    Modelagem de retornos financeiros e cisnes negros.
    
    A Distribuição Wilcke aqui captura o comportamento leptocúrtico (caudas gordas)
    dos retornos de ativos.
    
    - Alpha baixo (< 2) implica variância infinita teórica (regime de Lévy).
    - Gamma modula a assimetria na formação de bolhas ou crashes.
    """
    
    def __init__(self, alpha_tail=2.5, volatilidade_base=0.02, gamma_crash=1.0):
        self.alpha = alpha_tail
        self.beta = volatilidade_base
        self.gamma = gamma_crash
        
    def simular_retornos(self, dias=252):
        """
        Simula retornos absolutos |r_t|.
        Para retornos com sinal, assumimos simetria ou multiplicamos por sinal aleatório.
        """
        # Magnitude dos choques
        shocks = wilcke.rvs(alpha=self.alpha, gamma_param=self.gamma, size=dias) * self.beta
        
        # Sinais aleatórios (+1 ou -1)
        sinais = np.random.choice([-1, 1], size=dias)
        
        return shocks * sinais

    def simular_preco(self, preco_inicial=100.0, dias=252):
        retornos = self.simular_retornos(dias)
        # Caminho multiplicativo: P_t = P_{t-1} * exp(r_t)
        # Aproximação geométrica browniana modificada
        fator_crescimento = np.exp(retornos)
        caminho_preco = np.cumprod(np.insert(fator_crescimento, 0, 1.0)) * preco_inicial
        return caminho_preco
