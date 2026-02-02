import numpy as np
from ..nucleo import wilcke

class SimulacaoCidades:
    """
    Simula o crescimento urbano e a distribuição de tamanho de cidades
    usando a Distribuição Wilcke.
    
    A Lei de Zipf tradicional expõe um expoente de cauda s=1 (alpha=1).
    A Wilcke permite flexibilizar isso, assumindo barreiras de crescimento (gamma)
    e escalas variáveis (beta).
    """
    
    def __init__(self, alpha=1.1, beta=10000, gamma_param=0.5):
        """
        Args:
            alpha (float): Expoente de Pareto generalizado (Zipf se ~1.0).
            beta (float): População "escala" mínima efetiva.
            gamma_param (float): Complexidade da barreira de entrada/fundação.
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma_param = gamma_param
        
    def gerar_sistema_urbano(self, n_cidades=5000):
        """
        Gera uma realização estocástica de um sistema de cidades.
        """
        # A distribuição Wilcke gera valores normalizados (x/beta).
        # Multiplicamos por beta para obter a população real.
        populacoes_norm = wilcke.rvs(alpha=self.alpha, gamma_param=self.gamma_param, size=n_cidades)
        populacoes = populacoes_norm * self.beta
        
        # Ordenar decrescentemente (Rank-Size)
        populacoes = np.sort(populacoes)[::-1]
        return populacoes

    def analise_zipf(self, populacoes):
        """
        Retorna o log(rank) vs log(size) para verificação.
        """
        ranks = np.arange(1, len(populacoes) + 1)
        return np.log10(ranks), np.log10(populacoes)
