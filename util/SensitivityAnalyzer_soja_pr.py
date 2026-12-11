"""
Analise de sensibilidade (Morris) e carregamento dos NetCDF da soja no Parana (BR-DWGD).
"""
import glob
import os
import shutil

import numpy as np
import pandas as pd
import xarray as xr

from pcse.base import ParameterProvider
from pcse.input import CABOFileReader, YAMLAgroManagementReader
from pcse.input import YAMLCropDataProvider
from pcse.input.sitedataproviders import WOFOST72SiteDataProvider
from pcse.models import Wofost72_WLP_FD

from SALib.analyze import morris as morris_analyzer_salib
from SALib.sample import morris as morris_sampler

from util.utils_soja_pr import (clamp_rdi_rdmcr, configure_parameter_tables, create_weather_data_provider,
                                map_info_soja_pr, safe_elevation, update_agro_management_file_soja_pr)


class SoyNetCDFDataLoader:
    """
    Carrega os arquivos point_id_*.nc gerados por 3.Climatic_data_Soja_PR.ipynb, que ja armazenam
    as variaveis no formato do WOFOST (IRRAD, TMIN, TMAX, T2M, VAP, RAIN, WIND): so remontamos o DataFrame.
    """

    def __init__(self, data_dir, results_dir=None):
        """
        Inicializa o carregador de dados NetCDF.

        Args:
            data_dir: Diretório contendo os arquivos .nc
            results_dir: Diretório onde os resultados são salvos (opcional)
        """
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.nc_files = glob.glob(os.path.join(data_dir, "point_id_*.nc"))
        print(f"Encontrados {len(self.nc_files)} arquivos NetCDF")

    @staticmethod
    def convert_to_wofost_format(ds):
        n = len(ds['date'])
        yield_values = ds['yield'].values if 'yield' in ds.data_vars else np.full(n, np.nan)
        dyield_values = ds['dyield'].values if 'dyield' in ds.data_vars else np.full(n, np.nan)

        return pd.DataFrame({
            'date': ds['date'].values,
            'IRRAD': ds['IRRAD'].values,
            'TMIN': ds['TMIN'].values,
            'TMAX': ds['TMAX'].values,
            'T2M': ds['T2M'].values,
            'VAP': ds['VAP'].values,
            'RAIN': ds['RAIN'].values,
            'WIND': ds['WIND'].values,
            'yield': yield_values,
            'dyield': dyield_values,
        })

    @staticmethod
    def get_point_info(nc_file):
        """
        Extrai informações do ponto (coordenadas, cluster, ID).

        Args:
            nc_file: Caminho do arquivo NetCDF

        Returns:
            Dicionário com as informações do ponto
        """
        with xr.open_dataset(nc_file) as ds:
            point_id = os.path.basename(nc_file).replace('point_id_', '').replace('.nc', '')

            info = {
                'point_id': point_id,
                'latitude': float(ds.attrs['latitude']),
                'longitude': float(ds.attrs['longitude']),
                'cluster_id': ds.attrs.get('cluster_id', None),
                'country': ds.attrs.get('country', 'Brazil'),  # Extrair país do arquivo
                'beta_0': ds.variables['dyield'].attrs['beta_0'],
                'beta_1': ds.variables['dyield'].attrs['beta_1']
            }

        return info

    def load_point_data(self, nc_file):
        """
        Carrega todos os dados de um ponto específico.

        Args:
            nc_file: Caminho do arquivo NetCDF

        Returns:
            Tupla (info_dict, dataframe_convertido)
        """
        with xr.open_dataset(nc_file) as ds:
            info = self.get_point_info(nc_file)

            try:
                if 'elevation_m' in ds.attrs:
                    elev_value = ds.attrs['elevation_m']
                    if elev_value is None or pd.isna(elev_value):
                        info['elevation'] = np.nan
                    else:
                        info['elevation'] = float(elev_value)
                else:
                    info['elevation'] = np.nan
            except (ValueError, TypeError, KeyError):
                info['elevation'] = np.nan

            df = self.convert_to_wofost_format(ds)

        return info, df

    def sample_points_by_cluster(self, n_points_per_cluster=100):
        """
        Seleciona amostra estratificada de pontos por cluster, considerando análises já realizadas.

        Args:
            n_points_per_cluster: Número total de pontos desejados por cluster

        Returns:
            Lista de caminhos dos arquivos selecionados
        """
        # Verificar arquivos já analisados (apenas se results_dir foi fornecido)
        analyzed_by_cluster = {}

        if self.results_dir and os.path.exists(self.results_dir):
            existing_results = glob.glob(os.path.join(self.results_dir, "SA_MORRIS_cluster*_point*.csv"))

            # Extrair pontos já analisados por cluster
            for result_file in existing_results:
                basename = os.path.basename(result_file)
                # Formato: SA_MORRIS_cluster{cluster_id}_point{point_id}.csv
                if basename.startswith("SA_MORRIS_cluster") and "_point" in basename:
                    try:
                        cluster_part = basename.split("_cluster")[1].split("_point")[0]
                        point_part = basename.split("_point")[1].replace(".csv", "")
                        cluster_id = int(cluster_part)
                        point_id = point_part

                        if cluster_id not in analyzed_by_cluster:
                            analyzed_by_cluster[cluster_id] = []
                        analyzed_by_cluster[cluster_id].append(point_id)
                    except (IndexError, ValueError):
                        continue

        # Obter cluster_id de todos os arquivos
        cluster_mapping = {}

        for nc_file in self.nc_files:
            info = self.get_point_info(nc_file)
            cluster_id = info['cluster_id']
            point_id = info['point_id']

            if cluster_id not in cluster_mapping:
                cluster_mapping[cluster_id] = []

            cluster_mapping[cluster_id].append((nc_file, point_id))

        print(f"\n{'='*60}")
        print("VERIFICAÇÃO DE PONTOS ANALISADOS")
        print(f"{'='*60}")

        for cluster_id in sorted(cluster_mapping.keys()):
            n_analyzed = len(analyzed_by_cluster.get(cluster_id, []))
            n_total = len(cluster_mapping[cluster_id])
            print(f"Cluster {cluster_id}: {n_analyzed}/{n_points_per_cluster} pontos já analisados (total disponível: {n_total})")

        # Amostrar pontos de cada cluster
        selected_files = []

        for cluster_id, files_info in cluster_mapping.items():
            analyzed_points = set(analyzed_by_cluster.get(cluster_id, []))
            n_already_analyzed = len(analyzed_points)

            # Calcular quantos pontos ainda precisam ser analisados
            n_remaining = n_points_per_cluster - n_already_analyzed

            if n_remaining <= 0:
                print(f"\n✅ Cluster {cluster_id}: Meta de {n_points_per_cluster} pontos já atingida!")
                continue

            # Filtrar arquivos não analisados
            available_files = [
                (nc_file, point_id) for nc_file, point_id in files_info
                if point_id not in analyzed_points
            ]

            if not available_files:
                print(f"\n⚠️  Cluster {cluster_id}: Sem novos pontos disponíveis para análise")
                continue

            # Amostrar apenas os pontos necessários
            n_sample = min(n_remaining, len(available_files))

            # Extrair apenas os caminhos dos arquivos para amostragem
            available_nc_files = [nc_file for nc_file, _ in available_files]
            sampled = np.random.choice(available_nc_files, size=n_sample, replace=False)
            selected_files.extend(sampled)

            print(f"\n📊 Cluster {cluster_id}:")
            print(f"   - Já analisados: {n_already_analyzed}")
            print(f"   - Restantes necessários: {n_remaining}")
            print(f"   - Disponíveis para análise: {len(available_files)}")
            print(f"   - Selecionados agora: {n_sample}")

        print(f"\n{'='*60}")
        print(f"TOTAL DE NOVOS PONTOS SELECIONADOS: {len(selected_files)}")
        print(f"{'='*60}\n")

        return selected_files


class SoyMorrisScreeningAnalyzerPR:
    """Morris screening para soja/PR."""

    CROP_NAME = 'soybean'
    VARIETY_NAME = 'Soybean_VanHeemst_1988'

    # TWSO do PCSE ja esta em kg/ha, mesma unidade do IBGE/SIDRA 5457 (var. 112).
    TWSO_TO_KG_HA = 1.0

    def __init__(self, bounds, paths, nc_loader):
        """
        Inicializa o analisador de sensibilidade.

        Args:
            bounds: Dicionário com os limites dos parâmetros
            paths: Dicionário com os caminhos dos arquivos
            nc_loader: Instância de SoyNetCDFDataLoader
        """
        self.bounds = bounds
        self.paths = paths
        self.nc_loader = nc_loader
        self.problem = {
            'num_vars': len(bounds),
            'names': list(bounds.keys()),
            'bounds': list(bounds.values())
        }
        import logging
        self.logger = logging.getLogger('pcse')
        self.logger.setLevel(logging.ERROR)

    def run_wofost_model(self, model_params, parameters, weather, agromanagement):
        """Roda o WOFOST com os parametros dados e devolve o TWSO final (kg/ha), ou NaN se falhar."""
        try:
            configure_parameter_tables(model_params, parameters)
            wofost = Wofost72_WLP_FD(parameters, weather, agromanagement)
            wofost.run_till_terminate()
            output = wofost.get_output()
            return output[-1].get('TWSO', 0) * self.TWSO_TO_KG_HA if output else np.nan
        except Exception as e:
            self.logger.error(f"Erro na simulação WOFOST: {e}")
            return np.nan

    def extract_model_params(self, X):
        return clamp_rdi_rdmcr(dict(zip(self.problem['names'], X)))

    def execute_morris_screening_for_point(self, params):
        nc_file, param_values, cluster_id = params

        point_info, weather_df = self.nc_loader.load_point_data(nc_file)
        point_id = point_info['point_id']

        print(f"\nIniciando Morris Screen (soja/PR) para: Point {point_id} (Cluster {cluster_id})")

        result_file = os.path.join(
            self.paths['RESULTS'],
            f"SA_MORRIS_cluster{cluster_id}_point{point_id}.csv"
        )

        if os.path.exists(result_file):
            print(f"Resultado ja existe para Point {point_id}. Carregando...")
            return pd.read_csv(result_file)

        try:
            LAT = point_info['latitude']
            LON = point_info['longitude']

            start_date = pd.to_datetime(weather_df['date'].iloc[0])

            calendar_info = map_info_soja_pr()
            soil_file = calendar_info['soil_file']

            cropfile = YAMLCropDataProvider(fpath=self.paths['CROP'])
            cropfile.set_active_crop(self.CROP_NAME, self.VARIETY_NAME)

            soil_path = os.path.join(os.path.dirname(self.paths['SOIL']), soil_file)
            soildata = CABOFileReader(fname=soil_path)
            sitedata = WOFOST72SiteDataProvider(WAV=100)

            elevation = safe_elevation(point_info.get('elevation', np.nan))
            weather = create_weather_data_provider(weather_df, LAT, LON, elevation)

            agro_path_temp = self.paths['AGRO'] + f'_temp_{point_id}.yaml'
            shutil.copy(self.paths['AGRO'], agro_path_temp)
            update_agro_management_file_soja_pr(agro_path_temp, start_date)

            agromanagement = YAMLAgroManagementReader(agro_path_temp)
            parameters = ParameterProvider(
                cropdata=cropfile,
                soildata=soildata,
                sitedata=sitedata
            )

            Y = np.zeros(param_values.shape[0])

            print(f"Executando {param_values.shape[0]} simulacoes para Point {point_id}...")

            for i, X in enumerate(param_values):
                if i % 100 == 0:
                    print(f"  Progresso: {i}/{param_values.shape[0]} ({100 * i / param_values.shape[0]:.1f}%)")

                model_params = self.extract_model_params(X)
                Y[i] = self.run_wofost_model(
                    model_params,
                    parameters,
                    weather,
                    agromanagement
                )

            Si = morris_analyzer_salib.analyze(
                self.problem,
                param_values,
                Y,
                print_to_console=False
            )

            morris_results = pd.DataFrame({
                'parameter': Si['names'],
                'mu_star': Si['mu_star'],
                'sigma': Si['sigma'],
                'mu': Si['mu'],
                'point_id': point_id,
                'cluster_id': cluster_id,
                'latitude': LAT,
                'longitude': LON
            })

            morris_results.to_csv(result_file, index=False)
            print(f"Resultados salvos em {result_file}")

            if os.path.exists(agro_path_temp):
                os.remove(agro_path_temp)

            return morris_results

        except Exception as e:
            print(f"Erro ao executar screening para Point {point_id}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def run_analysis(self, n_points_per_cluster=100):
        """
        Orquestra a análise de sensibilidade usando dados NetCDF.

        Args:
            n_points_per_cluster: Número de pontos a amostrar por cluster
        """
        print("=== INICIANDO ANÁLISE DE SENSIBILIDADE (MORRIS SCREEN) ===")

        # Amostrar pontos por cluster (considera arquivos já analisados)
        selected_files = self.nc_loader.sample_points_by_cluster(n_points_per_cluster)

        if not selected_files:
            print("\n✅ Todos os pontos já foram analisados!")
            return None

        # Gerar amostras de Morris
        morris_samples = morris_sampler.sample(self.problem, N=100, num_levels=4)
        print(f"Amostra de Morris gerada com {morris_samples.shape[0]} pontos.")

        # Preparar tarefas por cluster
        tasks = []
        for nc_file in selected_files:
            point_info = self.nc_loader.get_point_info(nc_file)
            cluster_id = point_info['cluster_id']
            tasks.append((nc_file, morris_samples, cluster_id))

        # Executar análises com barra de progresso
        screening_results_list = []
        total_tasks = len(tasks)
        successful = 0
        failed = 0

        print(f"\n{'='*60}")
        print(f"EXECUTANDO {total_tasks} ANÁLISES")
        print(f"{'='*60}\n")

        for i, task in enumerate(tasks, 1):
            # Barra de progresso
            progress = (i / total_tasks) * 100
            bar_length = 40
            filled = int(bar_length * i / total_tasks)
            bar = '█' * filled + '░' * (bar_length - filled)

            print(f"\n[{bar}] {progress:.1f}% ({i}/{total_tasks})")
            print(f"{'─'*60}")

            try:
                result = self.execute_morris_screening_for_point(task)
                if result is not None:
                    screening_results_list.append(result)
                    successful += 1
                    print(f"✅ Análise concluída com sucesso!")
                else:
                    failed += 1
                    print(f"❌ Análise retornou resultado nulo")
            except Exception as e:
                failed += 1
                print(f"❌ Tarefa falhou: {e}")

        # Resumo final
        print(f"\n{'='*60}")
        print(f"RESUMO DA EXECUÇÃO")
        print(f"{'='*60}")
        print(f"✅ Sucessos: {successful}/{total_tasks}")
        print(f"❌ Falhas: {failed}/{total_tasks}")
        print(f"{'='*60}\n")

        if not screening_results_list:
            print("⚠️  Nenhum resultado válido foi obtido.")
            return None

        # Analisar resultados agregados
        important_params = self.analyze_overall_results(screening_results_list)

        # Análise por cluster
        self.analyze_results_by_cluster(screening_results_list)

        return important_params

    def analyze_results_by_cluster(self, screening_results_list):
        """
        Analisa os resultados de sensibilidade separados por cluster.

        Args:
            screening_results_list: Lista de DataFrames com resultados
        """
        if not screening_results_list:
            return

        combined = pd.concat(screening_results_list)

        print("\n\n" + "=" * 60)
        print("      ANÁLISE DE SENSIBILIDADE POR CLUSTER")
        print("=" * 60)

        for cluster_id in sorted(combined['cluster_id'].unique()):
            cluster_data = combined[combined['cluster_id'] == cluster_id]

            grouped = cluster_data.groupby('parameter').agg(
                mu_star=('mu_star', 'mean'),
                sigma=('sigma', 'mean'),
                mu=('mu', 'mean')
            ).reset_index()

            sorted_params = grouped.sort_values(by='mu_star', ascending=False)

            print(f"\n--- Cluster {cluster_id} ---")
            print(f"Número de pontos analisados: {cluster_data['point_id'].nunique()}")
            print("\nTop 10 parâmetros mais sensíveis:")
            print(sorted_params.head(10))

            # Salvar resultados agregados por cluster
            cluster_file = os.path.join(
                self.paths['RESULTS'],
                f"SA_MORRIS_cluster{cluster_id}_summary.csv"
            )
            sorted_params.to_csv(cluster_file, index=False)
            print(f"Resumo salvo em {cluster_file}")

        print("=" * 60)

    def analyze_overall_results(self, screening_results_list):
        """
        Analisa os resultados agregados de todos os clusters.

        Args:
            screening_results_list: Lista de DataFrames com resultados

        Returns:
            DataFrame com parâmetros importantes
        """
        if not screening_results_list:
            print("Nenhum resultado para analisar.")
            return None

        # Combinar todos os resultados
        combined = pd.concat(screening_results_list, ignore_index=True)

        # Agregar por parâmetro
        grouped = combined.groupby('parameter').agg({
            'mu_star': 'mean',
            'sigma': 'mean',
            'mu': 'mean'
        })

        # Ordenar por mu_star (sensibilidade)
        sorted_params = grouped.sort_values('mu_star', ascending=False)

        print("\n\n" + "=" * 60)
        print("      ANÁLISE GERAL DE SENSIBILIDADE")
        print("=" * 60)
        print(f"\nNúmero total de pontos analisados: {combined['point_id'].nunique()}")
        print(f"Número de clusters: {combined['cluster_id'].nunique()}")
        print("\nTop 15 parâmetros mais sensíveis (média geral):")
        print(sorted_params.head(15))

        # Salvar resultados gerais
        overall_file = os.path.join(
            self.paths['RESULTS'],
            "SA_MORRIS_overall_summary.csv"
        )
        sorted_params.to_csv(overall_file)
        print(f"\nResumo geral salvo em {overall_file}")

        # Identificar parâmetros importantes (mu_star > threshold)
        threshold = sorted_params['mu_star'].quantile(0.75)  # Top 25%
        important_params = sorted_params[sorted_params['mu_star'] > threshold]

        print(f"\nParâmetros importantes (mu_star > {threshold:.2f}):")
        print(important_params.index.tolist())

        return important_params
