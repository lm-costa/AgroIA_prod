"""
Utilitarios do pipeline "soja no Parana" (BR-DWGD + IBGE): caminhos, calendario agricola da soja,
agromanagement, limites dos parametros do WOFOST, aplicacao dos parametros calibrados e provider de clima.
"""
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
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
    Atualiza o arquivo de agromanagement usando o calendario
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


def WOFOST_bounds(param_list):
    """
    Define os limites dos parâmetros do WOFOST para otimização

    Args:
        param_list: Lista de parâmetros a serem otimizados

    Returns:
        Dicionário com os limites dos parâmetros
    """
    bounds = {
        # Parâmetros de tabelas - AMAXTB
        'AMAXTB000': (1.00, 70.00),  # Taxa máxima de assimilação de CO₂ em DVS 0.00 [kg.ha⁻¹.hr⁻¹]
        'AMAXTB014': (1.00, 70.00),  # Taxa máxima de assimilação de CO₂ em DVS 0.14 [kg.ha⁻¹.hr⁻¹]
        'AMAXTB082': (1.00, 70.00),  # Taxa máxima de assimilação de CO₂ em DVS 0.82 [kg.ha⁻¹.hr⁻¹]
        'AMAXTB200': (1.00, 70.00),  # Taxa máxima de assimilação de CO₂ em DVS 2.00 [kg.ha⁻¹.hr⁻¹]

        # Parâmetros de tabelas - TMPFTB
        'TMPFTB000': (0.000, 1.000),   # Fator de redução do AMAX em temperatura 0.0 °C
        'TMPFTB008': (0.000, 1.000),   # Fator de redução do AMAX em temperatura 8.0 °C
        'TMPFTB020': (0.000, 1.000),   # Fator de redução do AMAX em temperatura 20.0 °C
        'TMPFTB035': (0.000, 1.000),   # Fator de redução do AMAX em temperatura 35.0 °C
        'TMPFTB045': (0.000, 1.000),   # Fator de redução do AMAX em temperatura 45.0 °C

        # Parâmetros de tabelas - EFFTB
        'EFFTB000': (0.400, 0.500),    # Eficiência de uso da luz por folha única em temperatura 0.0 °C [kg.ha⁻¹.hr⁻¹.J ⁻¹.m².s]
        'EFFTB040': (0.400, 0.500),    # Eficiência de uso da luz por folha única em temperatura 40,0 °C [kg.ha⁻¹.hr⁻¹.J ⁻¹.m².s]

        # Parâmetros de tabelas - SLATB
        'SLATB000': (0.0007, 0.0042),  # Área foliar específica em DVS 0.00 [ha.kg⁻¹]
        'SLATB021': (0.0007, 0.0042),  # Área foliar específica em DVS 0.21 [ha.kg⁻¹]
        'SLATB029': (0.0007, 0.0042),  # Área foliar específica em DVS 0.29 [ha.kg⁻¹]
        'SLATB064': (0.0007, 0.0042),  # Área foliar específica em DVS 0.64 [ha.kg⁻¹]
        'SLATB100': (0.0007, 0.0042),  # Área foliar específica em DVS 1.00 [ha.kg⁻¹]
        'SLATB200': (0.0007, 0.0042),  # Área foliar específica em DVS 2.00 [ha.kg⁻¹]

        # Parâmetros de tabelas - RFSETB
        'RFSETB000': (0.250, 1.000),   # Fator de redução da senescência em DVS 0.00
        'RFSETB200': (0.250, 1.000),   # Fator de redução da senescência em DVS 2.00

        # Parâmetros básicos
        'CFET':  (0.8, 1.2),           # Fator de correção da taxa de transpiração
        'CVL':   (0.6, 0.76),          # Eficiência de conversão de assimilados em folhas [kg.kg⁻¹]
        'CVO':   (0.45, 0.85),         # Eficiência de conversão de assimilados em órgãos de armazenamento [kg.kg⁻¹]
        'CVR':   (0.65, 0.76),         # Eficiência de conversão de assimilados em raízes [kg.kg⁻¹]
        'CVS':   (0.63, 0.76),         # Eficiência de conversão de assimilados em caules [kg.kg⁻¹]
        'DEPNR': (1.0, 5.0),           # Número do grupo de culturas para depleção de água do solo
        'DLC':   (6.0, 18.0),          # Fotoperíodo crítico (limite inferior) [hr]
        'DLO':   (6.0, 18.0),          # Fotoperíodo ótimo para desenvolvimento [hr]
        'DVSEND':(1.0, 2.5),           # Estágio de desenvolvimento na colheita
        'DVSI':  (-0.1, 0.5),          # Estágio de desenvolvimento inicial
        'IAIRDU':(0, 1),               # Presença de dutos de ar nas raízes (0=não, 1=sim)
        'IDSL':  (0, 1),               # Dependência do desenvolvimento (0=temperatura, 1=+fotoperíodo, 2=+vernalização)
        'IOX':   (0, 1),               # Efeito de estresse por oxigênio (0=desativado, 1=ativado)
        'PERDL': (0, 0.1),             # Taxa máxima de morte das folhas por estresse hídrico [d⁻¹]
        'Q10':   (1.5, 2),             # Fator Q10 para respiração (aumento por 10 °C)
        'RDMCR': (50.0, 400.0),        # Profundidade máxima de enraizamento [cm]
        'RDI':   (10.0, 50.0),         # Profundidade inicial de enraizamento [cm]
        'RGRLAI':(0.007, 0.5),         # Taxa máxima de crescimento relativo do IAF [d⁻¹]
        'RML':   (0.002, 0.030),       # Taxa relativa de respiração de manutenção das folhas [d⁻¹]
        'RMO':   (0.002, 0.030),       # Taxa relativa de respiração de manutenção dos órgãos de armazenamento [d⁻¹]
        'RMR':   (0.002, 0.030),       # Taxa relativa de respiração de manutenção das raízes [d⁻¹]
        'RMS':   (0.002, 0.030),       # Taxa relativa de respiração de manutenção dos caules [d⁻¹]
        'RRI':   (0.000, 3.0),         # Taxa máxima de crescimento diário das raízes [cm.d⁻¹]
        'SLATB': (0.0007, 0.0042),     # Área foliar específica [ha.kg⁻¹]'SPA': (0.0, 0.0001),
        'SPAN':  (17, 50),             # Duração de vida das folhas a 35 °C [d]
        'TBASE': (-10.0, 10.0),        # Temperatura base para envelhecimento das folhas [°C]
        'TBASEM':(-10.0, 8.0),         # Temperatura base para emergência [°C]
        'TDWI':  (0.5, 300),           # Peso seco inicial total da cultura [kg.ha⁻¹]
        'TEFFMX':(18.0, 32.0),         # Temperatura efetiva máxima para emergência [°C]
        'TSUM1': (150, 1050),          # Soma térmica da emergência até antese [°C.d]
        'TSUM2': (600, 1550),          # Soma térmica da antese até maturidade [°C.d]
        'TSUMEM':(100, 170),           # Soma térmica da semeadura até emergência [°C.d]
    }

    if param_list == "all":
        return bounds

    return {param: bounds[param] for param in param_list if param in bounds}


def obter_elevacao_multiplas_fontes(lat, lon):
    """Tenta obter elevação de múltiplas fontes"""

    # Tentar NASA POWER primeiro
    try:
        api_url = (f"https://power.larc.nasa.gov/api/temporal/daily/point?start=20230101&end=20230101&latitude="
                   f"{lat}&longitude={lon}&community=ag&parameters=WS2M&header=true")
        response = requests.get(api_url, timeout=30)
        response.raise_for_status()
        data = response.json()

        if 'geometry' in data and 'coordinates' in data['geometry']:
            return float(data['geometry']['coordinates'][-1]), 'NASA_POWER'
    except:
        pass

    return None, None


def configure_parameter_tables(model_params, parameters):
    """Aplica os parâmetros calibrados ao ParameterProvider (tabelas substituídas por inteiro, escalares, DLO > DLC)."""

    # SLATB
    if any(key.startswith('SLATB') for key in model_params):
        slatb_values = []
        for dvs, key in [(0.00, 'SLATB000'), (0.21, 'SLATB021'), (0.29, 'SLATB029'),
                         (0.64, 'SLATB064'), (1.00, 'SLATB100'), (2.00, 'SLATB200')]:
            if key in model_params:
                slatb_values.extend([dvs, model_params[key]])
        if slatb_values:
            parameters.set_override("SLATB", slatb_values)

    # AMAXTB
    if any(key.startswith('AMAXTB') for key in model_params):
        amaxtb_values = []
        for dvs, key in [(0.00, 'AMAXTB000'), (0.14, 'AMAXTB014'),
                         (0.82, 'AMAXTB082'), (2.00, 'AMAXTB200')]:
            if key in model_params:
                amaxtb_values.extend([dvs, model_params[key]])
        if amaxtb_values:
            parameters.set_override('AMAXTB', amaxtb_values)

    # TMPFTB
    if any(key.startswith('TMPFTB') for key in model_params):
        tmpftb_values = []
        for tmp, key in [(0.00, 'TMPFTB000'), (8.00, 'TMPFTB008'), (20.0, 'TMPFTB020'),
                         (35.0, 'TMPFTB035'), (45.0, 'TMPFTB045')]:
            if key in model_params:
                tmpftb_values.extend([tmp, model_params[key]])
        if tmpftb_values:
            parameters.set_override("TMPFTB", tmpftb_values)

    # RFSETB
    if any(key.startswith('RFSETB') for key in model_params):
        rfsetb_values = []
        for dvs, key in [(0, 'RFSETB000'), (2, 'RFSETB200')]:
            if key in model_params:
                rfsetb_values.extend([dvs, model_params[key]])
        if rfsetb_values:
            parameters.set_override("RFSETB", rfsetb_values)

    # Parâmetros simples
    simple_params = [
        'SPAN', 'TSUM1', 'TDWI', 'RGRLAI', 'TSUMEM', 'TBASE', 'CVL',
        'CVR', 'CVS', 'Q10', 'RML', 'RMR', 'RMS', 'RDI', 'RRI', 'TSUM2',
        'CFET', 'CVO', 'DEPNR', 'DLC', 'DLO', 'DVSEND', 'DVSI', 'IAIRDU',
        'IDSL', 'IOX', 'PERDL', 'RDMCR', 'REFCO2L', 'RMO', 'SPA', 'TBASEM',
        'TEFFMX'
    ]

    for param in simple_params:
        if param in model_params:
            parameters.set_override(param, model_params[param])

    # Validação DLO > DLC
    if 'DLC' in model_params and 'DLO' in model_params:
        if model_params['DLO'] <= model_params['DLC']:
            dlc_adjusted = model_params['DLC']
            dlo_adjusted = dlc_adjusted + 0.1
            parameters.set_override('DLC', dlc_adjusted)
            parameters.set_override('DLO', dlo_adjusted)


def create_weather_data_provider(weather_df, latitude, longitude, elevation=None):
        """
        Provider de clima (Penman e Penman-Monteith) a partir do DataFrame dos NetCDF.
        """
        from pcse.base import WeatherDataProvider, WeatherDataContainer
        from pcse.util import penman, penman_monteith

        class NetCDFWeatherDataProvider(WeatherDataProvider):
            def __init__(self, weather_data, lat, lon, elev):
                WeatherDataProvider.__init__(self)

                self.latitude = lat
                self.longitude = lon
                self.elevation = elev if not pd.isna(elev) else np.nan

                # Coeficientes Angstrom (valores padrão do NASA POWER)
                self.angstA = 0.29
                self.angstB = 0.49

                self.weather_records = {}
                for _, row in weather_data.iterrows():
                    # Conversão de data
                    date_value = row['date']
                    if isinstance(date_value, pd.Timestamp):
                        day = date_value.date()
                    elif isinstance(date_value, np.datetime64):
                        day = pd.Timestamp(date_value).date()
                    else:
                        day = pd.to_datetime(date_value).date()

                    try:
                        # Calcular E0 e ES0 usando Penman
                        E0, ES0, _ = penman(
                            DAY=day,
                            LAT=lat,
                            ELEV=self.elevation,
                            TMIN=row['TMIN'],
                            TMAX=row['TMAX'],
                            AVRAD=row['IRRAD'],
                            VAP=row['VAP'],
                            WIND2=row['WIND'],
                            ANGSTA=self.angstA,
                            ANGSTB=self.angstB
                        )

                        # Calcular ET0 usando Penman-Monteith
                        ET0 = penman_monteith(
                            DAY=day,
                            LAT=lat,
                            ELEV=self.elevation,
                            TMIN=row['TMIN'],
                            TMAX=row['TMAX'],
                            AVRAD=row['IRRAD'],
                            VAP=row['VAP'],
                            WIND2=row['WIND']
                        )

                        # Converter de mm/d para cm/d
                        E0 = E0 / 10.0
                        ES0 = ES0 / 10.0
                        ET0 = ET0 / 10.0

                    except Exception as e:
                        print(f"Aviso: Erro ao calcular ET para {day}: {e}. Usando valores padrão.")
                        E0, ES0, ET0 = 0.0, 0.0, 0.0

                    wdc = WeatherDataContainer(
                        DAY=day,
                        LAT=lat,
                        LON=lon,
                        ELEV=self.elevation,
                        IRRAD=row['IRRAD'],
                        TMIN=row['TMIN'],
                        TMAX=row['TMAX'],
                        VAP=row['VAP'],
                        RAIN=row['RAIN'],
                        WIND=row['WIND'],
                        E0=E0,
                        ES0=ES0,
                        ET0=ET0
                    )
                    self.weather_records[day] = wdc

                self._first_date = min(self.weather_records.keys())
                self._last_date = max(self.weather_records.keys())

            def __call__(self, day, *args, **kwargs):
                return self.weather_records.get(day)

        if elevation is None or pd.isna(elevation):
            elevation = np.nan

        return NetCDFWeatherDataProvider(weather_df, latitude, longitude, elevation)
