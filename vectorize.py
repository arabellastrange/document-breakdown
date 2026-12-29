import logging
import os

import pandas as pd
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage, Document
from llama_index.core.schema import BaseNode

logger = logging.getLogger("agent_logger")
DOCUMENT_PATH = './docs'


# remember to delete stored vectors when new documents are added to the data so the old_storage is recreated,
# or use update index method
def load_write_index_nodes(path: str) -> tuple[VectorStoreIndex, [str, BaseNode]]:
    if not os.path.exists(path):
        documents = SimpleDirectoryReader(DOCUMENT_PATH, filename_as_id=True).load_data()
        logger.info(f'Indexing documents in {DOCUMENT_PATH}...')
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=path)
        logger.info(f'{len(documents)} documents indexed.')
    else:
        logger.info(f'Loading index from {path}...')
        storage_context = StorageContext.from_defaults(persist_dir=path)
        index = load_index_from_storage(storage_context)

    nodes = index.docstore.docs.values()
    return index, nodes
