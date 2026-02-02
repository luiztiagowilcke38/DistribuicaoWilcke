import matplotlib.pyplot as plt
import numpy as np
import os
from fonte.simulacoes.cidades import SimulacaoCidades
from fonte.simulacoes.galaxias import SimulacaoGalaxias
from fonte.simulacoes.formigueiros import SimulacaoFormigueiros
from fonte.simulacoes.mercado import SimulacaoMercado

def ensure_plots_dir():
    if not os.path.exists('plots'):
        os.makedirs('plots')

def plot_cidades():
    sim = SimulacaoCidades(alpha=1.1, beta=10000, gamma_param=0.6)
    pops = sim.gerar_sistema_urbano(n_cidades=3000)
    
    # Zipf Plot (Log-Log Rank-Size)
    ranks = np.arange(1, len(pops) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.loglog(ranks, pops, 'b-', alpha=0.9, linewidth=2, label='Dados Simulados (Wilcke)')
    plt.title('Dinâmica Urbana: Lei de Zipf Generalizada (Distribuição Wilcke)', fontsize=14)
    plt.xlabel('Rank (Log)', fontsize=12)
    plt.ylabel('População (Log)', fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.legend()
    plt.savefig('plots/cidades_zipf.png', dpi=300)
    plt.close()

def plot_galaxias():
    sim = SimulacaoGalaxias(alpha_mass=1.3)
    massas = sim.simular_universo_local(n_galaxias=5000)
    
    plt.figure(figsize=(10, 6))
    # Histograma em escala logarítmica
    plt.hist(massas, bins=np.logspace(np.log10(massas.min()), np.log10(massas.max()), 50), 
             density=True, alpha=0.7, color='purple', label='Massa Estelar')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Função de Massa Galáctica (Substituição Schechter)', fontsize=14)
    plt.xlabel('Massa Solar ($M_{\odot}$)', fontsize=12)
    plt.ylabel('Densidade de Probabilidade', fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.savefig('plots/galaxias_mass.png', dpi=300)
    plt.close()

def plot_formigueiros():
    sim = SimulacaoFormigueiros(alpha_bio=1.8)
    biomassa = sim.simular_ecosistema(n_colonias=1000)
    
    plt.figure(figsize=(10, 6))
    plt.hist(biomassa, bins=30, color='brown', alpha=0.7, density=True)
    plt.title('Distribuição de Biomassa em Colônias de Formigas', fontsize=14)
    plt.xlabel('Biomassa (g)', fontsize=12)
    plt.ylabel('Frequência Relativa', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('plots/formigueiros_bio.png', dpi=300)
    plt.close()

def plot_mercado():
    sim = SimulacaoMercado(alpha_tail=1.5, gamma_crash=0.8) # Alpha < 2 -> cauda muito pesada
    precos = sim.simular_preco(dias=500)
    
    plt.figure(figsize=(10, 6))
    plt.plot(precos, 'k-', linewidth=1)
    plt.title('Simulação de Preço de Ativo (Caminho Estocástico Wilcke)', fontsize=14)
    plt.xlabel('Tempo (Dias)', fontsize=12)
    plt.ylabel('Preço ($)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('plots/mercado_volatilidade.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    ensure_plots_dir()
    print("Gerando plot Cidades...")
    plot_cidades()
    print("Gerando plot Galaxias...")
    plot_galaxias()
    print("Gerando plot Formigueiros...")
    plot_formigueiros()
    print("Gerando plot Mercado...")
    plot_mercado()
    print("Concluído!")
