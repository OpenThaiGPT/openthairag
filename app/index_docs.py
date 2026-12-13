import os
import requests
import json
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 1000


def default_index_url():
    """Indexing endpoint; docker-compose publishes the API on host port 5001."""
    return os.environ.get('INDEX_URL', 'http://localhost:5001/index')


def split_into_chunks(content, max_chars=DEFAULT_MAX_CHARS):
    """
    Split a document into chunks of at most max_chars characters.

    The first line is treated as the title and repeated at the top of every
    chunk. Lines longer than the space left after the title are cut into
    pieces, and a chunk is only emitted if it has content besides the title.
    """
    lines = content.split('\n')
    title = lines[0]
    header = title + '\n'
    # Room left for body text in each chunk (keep at least half for very long titles)
    budget = max(max_chars // 2, max_chars - len(header))

    chunks = []
    body = ''
    for line in lines[1:]:
        pieces = [line[i:i + budget] for i in range(0, len(line), budget)] or ['']
        for piece in pieces:
            if len(header) + len(body) + len(piece) + 1 > max_chars:
                if body.strip():
                    chunks.append((header + body).strip())
                body = ''
            body += piece + '\n'
    if body.strip() or not chunks:
        chunks.append((header + body).strip())
    return chunks


def read_and_index_docs(docs_dir='./docs', index_url=None):
    """
    Read .txt files from the specified directory and index their contents.
    
    :param docs_dir: Directory containing the .txt files
    :param index_url: URL of the indexing endpoint (default: $INDEX_URL or http://localhost:5001/index)
    """
    if index_url is None:
        index_url = default_index_url()
    indexed_files = 0
    non_indexed_files = 0
    
    for filename in os.listdir(docs_dir):
        if filename.endswith('.txt'):
            file_path = os.path.join(docs_dir, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
                    
                # Split content into chunks of max 1000 characters, including the title in each chunk
                chunks = split_into_chunks(content)

                # Index each chunk separately
                file_indexed = True
                for chunk in chunks:
                    # Prepare the data for indexing
                    data = {
                        "text": chunk
                    }
                    
                    # Send the content to be indexed
                    response = requests.post(index_url, json=data)
                    
                    if response.status_code == 201:
                        logger.info(f"Successfully indexed chunk from {filename}")
                    else:
                        logger.error(f"Failed to index chunk from {filename}. Status code: {response.status_code}")
                        logger.error(f"Response: {response.text}")
                        file_indexed = False
                
                if file_indexed:
                    indexed_files += 1
                    logger.info(f"Finished indexing all chunks from {filename}")
                else:
                    non_indexed_files += 1
            
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
                non_indexed_files += 1

    logger.info(f"Indexing complete. Indexed files: {indexed_files}, Non-indexed files: {non_indexed_files}")

if __name__ == "__main__":
    read_and_index_docs()
