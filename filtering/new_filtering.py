import signal
from pathlib import Path
import os
import py7zr
import logging
import re
import shutil

def main():
    signal.signal(signal.SIGINT, error_handler)

    raw_dir = Path(r'D:\rais\dados\brutos')
    filtered_dir = Path(r'D:\rais\dados\filtrados')

    parse_directory(raw_dir, filtered_dir)

def parse_directory(raw_dir, filtered_dir):
    for parent_dir, _, files in os.walk(raw_dir):
        if should_skip_directory(parent_dir):
            continue

        compressed_files = [f for f in files if f.endswith('.7z')]
        for file in compressed_files:
            if should_skip_compressed_file(file):
                continue

            filepath = Path(parent_dir) / file
            handle_compressed_file(filepath, filtered_dir)

def error_handler(signum=None, frame=None, should_exit=True):
    if current_chunks_dir and current_chunks_dir.exists():
        logging.info(f'\nCleaning up chunks directory: {current_chunks_dir}')
        shutil.rmtree(current_chunks_dir)
    if current_extracted_file and os.path.exists(current_extracted_file):
        logging.info(f'Cleaning up extracted file: {current_extracted_file}')
        os.remove(current_extracted_file)
    
    if should_exit:
        exit(0)

def should_skip_directory(directory):
    ignore = ['legado', '2018', '2019', '2020']
    return any(i in directory.lower() for i in ignore)

def handle_compressed_file(filepath: Path, filtered_data_dir):
    global current_chunks_dir, current_extracted_file, reader

    filename = filepath.name
    parent_dir = filepath.parent
    
    if filename == 'RJ2008ID.7z': # TODO
        logging.info(f'ignoring {filename}')
        return

    inner_files = retrieve_inner_files(filepath)

    # Inner file: e.g. RJ2008ID.TXT
    for inner_file in inner_files:
        if should_skip_file(inner_file):
            continue

        year = extract_number_from_filename(inner_file)
        state = extract_state_from_filename(inner_file)
        
        chunks_dir = Path(filtered_data_dir) / year / state
        chunks_dir.mkdir(parents=True, exist_ok=True)

        if has_been_processed(chunks_dir):
            logging.info(f'Skipping {inner_file} - state directory already processed')
            continue
        
        separator()
          
        logging.info(f'Extraindo: {inner_file}...')

        try:
            # Extract the file to the original location
            inner_file_path = extract_inner_file(parent_dir, str(filepath), inner_file)
            current_extracted_file = inner_file_path

            current_chunks_dir = chunks_dir

            reader.read_and_save_chunks(
                inner_file_path,
                str(chunks_dir),
                chunk_size=500000,
                year=year
            )

            os.remove(inner_file_path)
            current_extracted_file = None
            current_chunks_dir = None

        except Exception as e:
            logging.exception(f'Erro ao processar {inner_file}: {e}')
            error_handler(should_exit=False)
            current_extracted_file = None
            current_chunks_dir = None
            continue

def extract_inner_file(root, compressed_file_path, inner_file):
    with py7zr.SevenZipFile(compressed_file_path, mode='r') as z:
        z.extract(path=root, targets=[inner_file])
    return os.path.join(root, inner_file)

def extract_number_from_filename(filename):
    # AL2014ID.txt -> 2014
    match = re.search(r'(\d+).*?ID', filename)
    if not match:
        raise ValueError('Número não encontrado no nome do arquivo')
    return match.group(1)

def extract_state_from_filename(filename):
    # AL2014ID.txt -> AL
    match = re.search(r'^([A-Z]{2})\d+ID', filename)
    if not match:
        raise ValueError('Estado não encontrado no nome do arquivo')
    return match.group(1)

def has_been_processed(state_dir: Path) -> bool:
    """Check if a state directory has been processed by looking for chunk files"""
    if not state_dir.exists():
        return False
    
    # Check if there are any chunk files in the directory
    chunk_files = list(state_dir.glob('chunk_*.parquet.zstd'))
    return len(chunk_files) > 0

def separator():
    print('-' * 60)

def retrieve_inner_files(compressed_file):
    with py7zr.SevenZipFile(compressed_file, mode='r') as z:
        return z.getnames() or []

def should_skip_compressed_file(filename):
    return 'estb' in filename.lower()

def should_skip_file(filename):
    return filename.startswith('sp08')
