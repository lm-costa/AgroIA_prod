"""
Utilitarios especificos do pipeline paralelo "soja no Parana" (BR-DWGD + IBGE).

Este modulo NAO altera util/utils.py (pipeline de milho global) -- ele reusa
as funcoes genericas de la (WOFOST_bounds, get_status_message,
obter_elevacao_multiplas_fontes, configure_pcse_logging) e define apenas o
que e especifico desta demanda: caminhos proprios (para nao colidir com os
dados de milho), o calendario agricola da soja no PR e uma variante da
atualizacao do arquivo de agromanagement que usa esse calendario.
"""
import os
from datetime import datetime, timedelta

import pandas as pd
import yaml

# Altitude media aproximada do planalto paranaense, usada como fallback
# quando obter_elevacao_multiplas_fontes() nao consegue obter a elevacao real
# de um municipio (ex: falha pontual na API da NASA POWER). ELEV so entra na
# correcao atmosferica do calculo de ET0/radiacao -- um valor medio e muito
# mais seguro do que propagar NaN, que o PCSE rejeita (WeatherDataContainer
# valida ELEV contra o intervalo -300..6000 e nao aceita NaN).
DEFAULT_ELEVATION_PR = 760.0


def safe_elevation(value, default=DEFAULT_ELEVATION_PR):
    """Retorna `value` como float, ou `default` se `value` for None/NaN."""
    if value is None or pd.isna(value):
        return default
    return float(value)


def clamp_rdi_rdmcr(model_params):
    """
    Corrige RDI > RDMCR quando os dois aparecem juntos no dicionario de
    parametros do WOFOST.

    RDI (profundidade inicial de enraizamento, 10-50 cm) e RDMCR
    (profundidade maxima de enraizamento, 50-400 cm) sao sorteados de forma
    independente pelo NLOPT/Morris dentro dos seus proprios intervalos, mas
    fisicamente RDI nunca pode exceder RDMCR. Como as faixas se sobrepoem
    (10-50 vs 50-400), essa combinacao invalida acontece com frequencia e e
    uma provavel fonte adicional (alem das flags IDSL/IAIRDU/IOX ja
    excluidas) do erro 'NoneType' object has no attribute 'add_variable' na
    inicializacao do WOFOST.
    """
    if 'RDI' in model_params and 'RDMCR' in model_params:
        if model_params['RDI'] > model_params['RDMCR']:
            model_params = dict(model_params)
            model_params['RDI'] = model_params['RDMCR']
    return model_params


def setup_paths_soja_pr():
    """
    Configura os caminhos usados pelo pipeline soja/PR, em uma sub-arvore
    separada de inputs/data e output para nao colidir com o pipeline de
    milho existente.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "inputs", "data", "soja_pr")
    agro_dir = os.path.join(base_dir, "inputs", "data", "agro")

    paths = {
        'BASE': base_dir,
        'DATA': data_dir,
        'COORDINATES': os.path.join(data_dir, "coordinates_pr.xlsx"),
        'COMPLETO': os.path.join(data_dir, "completo"),
        'AGRO': os.path.join(agro_dir, 'agro_soybean_pr.agro'),
        'CROP': os.path.join(base_dir, "inputs", "data", 'crop'),
        'SOIL': os.path.join(base_dir, "inputs", "data", "soil", "ec4.soil"),
        # Dados brutos do BR-DWGD (fora do repositorio); AGROIA_WEATHER_RAW sobrescreve o padrao.
        'WEATHER_RAW': os.environ.get('AGROIA_WEATHER_RAW', r"D:\_py\Clima_AgroIA\data-raw\xavier-data"),
        'RESULTS': os.path.join(base_dir, "output", "soja_pr", "Sensitivity Analysis"),
        'OPTIMIZATION': os.path.join(base_dir, "output", "soja_pr", "Optimization"),
    }

    os.makedirs(paths['DATA'], exist_ok=True)
    os.makedirs(paths['COMPLETO'], exist_ok=True)
    os.makedirs(paths['RESULTS'], exist_ok=True)
    os.makedirs(paths['OPTIMIZATION'], exist_ok=True)

    return paths


# Teto do ciclo (dias). 120 truncava parte dos ciclos simulados com parametros
# padrao em amostra do estado todo (~17% sem atingir maturacao, DVS<2); com 140
# ~99% completam. No cluster 3.0 o teto nao pesou (piloto 120 vs 140 identico),
# entao 140 e o valor mais seguro para os demais clusters.
DEFAULT_MAX_DURATION_DAYS = 140


def map_info_soja_pr():
    """
    Calendario agricola e solo de referencia para a soja no Parana.

    Semeadura em novembro e duracao maxima de 140 dias -- e apenas um teto de
    seguranca para o AgroManagement: a colheita real e determinada
    dinamicamente pelo WOFOST quando o estagio de desenvolvimento (DVS)
    atinge DVSEND, entao ciclos mais curtos terminam antes desse teto sem
    problema.

    O arquivo de solo e 'ec4.soil' (perfil EC4-fine, oficial WOFOST) em vez
    do 'ec3.soil' generico usado no pipeline de milho: dos 4 perfis EC
    padrao (EC2/EC3/EC4/EC6), EC4-fine e o numericamente mais proximo dos
    valores medidos de Latossolo Vermelho distroferrico -- o solo dominante
    na faixa produtora de soja do PR (derivado de basalto, muito argiloso).
    E uma proxy (os perfis EC sao cenarios genericos, nao um levantamento de
    solo do PR), nao uma medicao local.
    """
    # SOJA_PR_MAX_DURATION permite testar outro teto de duracao sem editar o
    # codigo (usado nos experimentos de calibracao); o padrao e DEFAULT_MAX_DURATION_DAYS (140).
    info = {
        'calendar': "Nov-Mar",
        'sowing_month': int(os.environ.get('SOJA_PR_SOWING_MONTH', 11)),
        'sowing_day': int(os.environ.get('SOJA_PR_SOWING_DAY', 1)),
        'max_duration': int(os.environ.get('SOJA_PR_MAX_DURATION', DEFAULT_MAX_DURATION_DAYS)),
        'soil_file': 'ec4.soil',
    }
    # Experimentos: agua inicial (WAV, cm) e dias de balanco hidrico antes do plantio. So entram
    # quando definidos, para nao invalidar checkpoints das rodadas com o padrao.
    for key, var in (('wav', 'SOJA_PR_WAV'), ('spinup_days', 'SOJA_PR_SPINUP_DAYS')):
        if os.environ.get(var):
            info[key] = int(os.environ[var])
    return info


def update_agro_management_file_soja_pr(agro_path, start_date):
    """
    Variante de util.utils.update_agro_management_file usando o calendario
    da soja no PR (map_info_soja_pr) em vez do map_info() generico do
    pipeline de milho.
    """
    calendar_info = map_info_soja_pr()
    duration_days = calendar_info['max_duration']
    start_month = calendar_info['sowing_month']

    if not isinstance(start_date, datetime):
        if hasattr(start_date, 'year'):
            crop_start_dt = datetime.combine(start_date, datetime.min.time())
        else:
            crop_start_dt = datetime.fromisoformat(str(start_date))
    else:
        crop_start_dt = start_date

    crop_start_dt = crop_start_dt.replace(month=start_month, day=calendar_info['sowing_day'])
    crop_end_dt = crop_start_dt + timedelta(days=duration_days)

    with open(agro_path, 'r') as f:
        agro_data = yaml.safe_load(f)

    campaign_list = agro_data.get('AgroManagement')
    if not isinstance(campaign_list, list):
        print(f"Warning: 'AgroManagement' key not found or is not a list in {agro_path}")
        return

    if campaign_list:
        campaign_definition = campaign_list[0]
        campaign_details = next(iter(campaign_definition.values()))

        if 'CropCalendar' in campaign_details:
            crop_calendar = campaign_details['CropCalendar']
            crop_calendar['crop_start_date'] = crop_start_dt.date()
            crop_calendar['crop_end_date'] = crop_end_dt.date()
            # O PCSE encerra a cultura em max_duration dias (crop_end_type
            # 'maturity'), nao em crop_end_date. Sem isto o valor fixo do
            # .agro divergia do usado para montar a janela de clima.
            crop_calendar['max_duration'] = duration_days

        # A campanha pode comecar antes do plantio (solo nu), para a agua do solo vir da chuva.
        campaign_start = crop_start_dt - timedelta(days=calendar_info.get('spinup_days', 0))
        new_campaign_definition = {campaign_start.date(): campaign_details}
        agro_data['AgroManagement'][0] = new_campaign_definition

    with open(agro_path, 'w') as f:
        yaml.dump(agro_data, f, default_flow_style=False, sort_keys=False)


# Umidade-padrao de comercializacao da soja no Brasil (Instrucao Normativa
# MAPA no 11/2018, classificacao de soja): 13% de umidade, base umida. O
# rendimento do IBGE/LSPA (tabela 5457) e publicado nessa base, mas TWSO do
# WOFOST e materia seca (0% de umidade) -- comparar os dois direto embute um
# vies sistematico constante de ~13% no alvo de calibracao. `dyield`
# permanece intocado (e o dado publicado, ja detrended); a conversao e
# aplicada so no ponto de uso da calibracao, nunca sobrescrevendo o valor
# original.
SOYBEAN_MOISTURE_STANDARD = 0.13


def to_dry_matter(yield_fresh_basis):
    """Converte produtividade da base umida padrao (13%) para materia seca."""
    return yield_fresh_basis * (1.0 - SOYBEAN_MOISTURE_STANDARD)


def safra_ano_colheita(date):
    """
    Converte uma data para o 'ano-safra' (ano de colheita) da soja no PR,
    assumindo semeadura em out-nov e colheita em fev-mai do ano seguinte:
    meses >= 7 (jul-dez) pertencem a safra colhida no ano seguinte,
    meses < 7 (jan-jun) pertencem a safra colhida no proprio ano.

    Essa e a mesma convencao usada pelo IBGE/LSPA para rotular a produtividade
    de lavouras de segunda quinzena do ano (a "safra 2015/16" e publicada sob
    ano=2016).
    """
    year = date.year
    month = date.month
    return year + 1 if month >= 7 else year
