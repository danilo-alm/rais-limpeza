import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional
import time

import py7zr
import pandas as pd
import numpy as np

from dataset_reader import DatasetReader
from .cnae_and_cbo_manager import CnaeAndCboManager


class RaisFilterRunner:
    IGNORED_DIR_TOKENS = ('legado',)
    SKIPPED_ARCHIVES = {'RJ2008ID.7z'}
    N_STATES_BRAZIL = 27

    def __init__(self, raw_dir: Path, filtered_dir: Path, reader: DatasetReader, chunk_size: int = 500_000):
        self.raw_dir = Path(raw_dir)
        self.filtered_dir = Path(filtered_dir)
        self.reader = reader
        self.chunk_size = chunk_size
        self.current_chunks_dir: Optional[Path] = None
        self.current_extracted_file: Optional[Path] = None
        self.map_city_to_state = {
            key: val.split('-')[0].upper()
            for key, val in CnaeAndCboManager.city_codes.items()
        }

    def run(self):
        self._parse_directory()
    
    def _handle_interrupt(self, signum, frame):
        logging.info('Interrupt received. Finishing current cleanup...')
        self._cleanup_failure()
        exit(1)

    def _parse_directory(self):
        for parent_dir, _, files in os.walk(self.raw_dir):
            if self._should_skip_directory(parent_dir):
                continue

            compressed_files = [f for f in files if f.endswith('.7z')]

            valid_files = [f for f in compressed_files if not self._should_skip_compressed_file(f)]
            is_by_state = len(valid_files) == self.N_STATES_BRAZIL

            for filename in valid_files:
                filepath = Path(parent_dir) / filename
                self._handle_compressed_file(filepath, is_by_state)

    def _handle_compressed_file(self, filepath: Path, is_state: bool):
        if filepath.name in self.SKIPPED_ARCHIVES:
            logging.info(f'Ignoring archive {filepath.name}')
            return

        if self._should_skip_compressed_file(filepath.name):
            return

        inner_files = self._retrieve_inner_files(filepath)
        for inner_file in inner_files:
            self._process_inner_file_entry(filepath, inner_file, is_state)

    def _process_inner_file_entry(self, archive_path: Path, inner_file: str, is_state: bool):
        if self._should_skip_file(inner_file):
            return

        year = self._extract_year(archive_path)

        state = None
        try:
            state = self._extract_state(inner_file)
        except Exception as e:
            if is_state:
                raise e

        chunks_dir = self._prepare_chunks_dir(year, state)

        if self._has_been_processed(chunks_dir):
            logging.info(f'Skipping {inner_file} - state directory already processed')
            return

        self._separator()
        logging.info(f'Extraindo: {inner_file}...')
        self._process_inner_file(archive_path, inner_file, chunks_dir, year, is_state)

    def _process_inner_file(self, archive_path: Path, inner_file: str, chunks_dir: Path, year: str, is_state: bool):
        try:
            self.current_extracted_file = archive_path.parent / inner_file
            extracted_path = self._extract_inner_file(archive_path.parent, archive_path, inner_file)
            self.current_chunks_dir = chunks_dir

            if is_state:
                self.reader.read_and_save_chunks(
                    str(extracted_path),
                    str(chunks_dir),
                    chunk_size=self.chunk_size,
                    year=year,
                )
                self._cleanup_success()
            else:
                municipio_series = self.extract_municipio_series(extracted_path)
                estados = municipio_series.map(self.map_city_to_state).rename('Estado')

                for estado in estados.unique():
                    estado_output_dir = chunks_dir / estado

                    if self._has_been_processed(estado_output_dir):
                        logging.info(f'{estado} ({year}) already filtered')
                        continue

                    skip = np.concatenate([[False], estados != estado])  # keep header

                    logging.info(f'\nprocessing {estado} ({year}) from {inner_file}...')
                    try:
                        self.reader.read_and_save_chunks(
                            file_path=str(extracted_path),
                            output_dir=str(estado_output_dir),
                            chunk_size=self.chunk_size,
                            year=year,
                            skiprows=lambda x: skip[x]
                        )
                    except Exception as e:
                        logging.exception(f'Erro ao processar {estado} ({year}): {e}')
                        continue

                self._cleanup_success()
        except KeyboardInterrupt:
            logging.info('Interrupt received. Finishing current cleanup...')
            self._cleanup_failure()
            exit(0)
        except Exception as e:
            logging.exception(f'Erro ao processar {inner_file}: {e}')
            self._cleanup_failure()

    def extract_municipio_series(self, filepath: Path):
        cols = pd.read_csv(filepath, nrows=0, sep=';', encoding='latin1').columns
        municipio_col = None

        municipio_col = 'Município' if 'Município' in cols else \
                        'MUNICIPIO' if 'MUNICIPIO' in cols else None
        if municipio_col is None:
            raise ValueError('Coluna de Município não encontrada no arquivo', filepath)
        
        return pd.read_csv(
            filepath,
            sep=';',
            encoding='latin1',
            usecols=[municipio_col],
            dtype=str
        ).squeeze()

    def _cleanup_success(self):
        self._remove_extracted_file()
        self.current_chunks_dir = None

    def _cleanup_failure(self):
        self._remove_chunk_dir()
        self._remove_extracted_file()

    def _remove_chunk_dir(self):
        if self.current_chunks_dir and self.current_chunks_dir.exists():
            logging.info(f'Cleaning up chunks directory: {self.current_chunks_dir}')
            shutil.rmtree(self.current_chunks_dir)
        self.current_chunks_dir = None

    def _remove_extracted_file(self):
        if self.current_extracted_file and self.current_extracted_file.exists():
            logging.info(f'Cleaning up extracted file: {self.current_extracted_file}')
            for attempt in range(5):
                try:
                    self.current_extracted_file.unlink()
                    break
                except PermissionError:
                    logging.warning(f'PermissionError when trying to delete {self.current_extracted_file}. Retrying in 5 seconds... (attempt {attempt + 1}/5)')
                    time.sleep(5)
        self.current_extracted_file = None

    def _prepare_chunks_dir(self, year: str, state: str) -> Path:
        chunks_dir = self.filtered_dir / year 
        if state:
            chunks_dir = chunks_dir / state
        chunks_dir.mkdir(parents=True, exist_ok=True)
        return chunks_dir

    @staticmethod
    def _extract_inner_file(root: Path, compressed_file_path: Path, inner_file: str) -> Path:
        with py7zr.SevenZipFile(str(compressed_file_path), mode='r') as archive:
            archive.extract(path=str(root), targets=[inner_file])
        return root / inner_file

    @staticmethod
    def _extract_year(filepath: Path) -> str:
        match = re.search(r'(\d+).*?ID', filepath.name)
        if match:
            return match.group(1)

        numbers = ''.join(re.findall(r'\d+', filepath.parent.name))
        if numbers:
            return numbers

        raise ValueError('Número não encontrado no nome do arquivo')

    @staticmethod
    def _extract_state(filename: str) -> str:
        match = re.search(r'^([A-Z]{2})\d+ID', filename)
        if not match:
            raise ValueError('Estado não encontrado no nome do arquivo')
        return match.group(1)

    @staticmethod
    def _has_been_processed(state_dir: Path) -> bool:
        if not state_dir.exists():
            return False
        return any(state_dir.glob('chunk_*.parquet.zstd'))

    @classmethod
    def _should_skip_directory(cls, directory: str) -> bool:
        lower_dir = str(directory).lower()
        return any(ignore in lower_dir for ignore in cls.IGNORED_DIR_TOKENS)

    @staticmethod
    def _should_skip_compressed_file(filename: str) -> bool:
        return 'estb' in filename.lower()

    @staticmethod
    def _should_skip_file(filename: str) -> bool:
        return filename.startswith('sp08')

    @staticmethod
    def _retrieve_inner_files(compressed_file: Path):
        with py7zr.SevenZipFile(str(compressed_file), mode='r') as archive:
            return archive.getnames() or []

    @staticmethod
    def _separator():
        print('-' * 60)


def setup_logging(log_file):
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.ERROR)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))

    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().addHandler(console_handler)

def main():
    raw_dir = Path(r'D:\rais\dados\brutos')
    filtered_dir = Path(r'D:\rais\dados\filtrados')
    reader = DatasetReader()

    setup_logging('filtering.log')
    RaisFilterRunner(raw_dir, filtered_dir, reader).run()


if __name__ == '__main__':
    main()
