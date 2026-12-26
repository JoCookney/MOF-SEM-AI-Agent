"""Selective literature retrieval extracted from the notebook. Network only on request."""
import json
import re
from datetime import datetime, timezone
from urllib.parse import quote
import xml.etree.ElementTree as ET
import requests

SCIENTIFIC_API_ENDPOINTS = {
    "OpenAlex": "https://api.openalex.org/works",
    "Crossref": "https://api.crossref.org/works",
    "Europe PMC": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
}

def normalize_doi(doi):
    if not doi:
        return None
    doi = str(doi).strip().lower()
    for prefix in ['https://doi.org/', 'http://doi.org/', 'https://dx.doi.org/', 'doi:']:
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return doi.strip() or None

def reconstruct_openalex_abstract(inverted_index):
    if not inverted_index:
        return None
    word_positions = [(position, word) for word, positions in inverted_index.items() for position in positions]
    return ' '.join((word for _, word in sorted(word_positions)))

def extract_publication_records(source, data):
    records = []
    if source == 'OpenAlex':
        for work in data.get('results', []):
            location = work.get('primary_location') or {}
            journal = location.get('source') or {}
            records.append({'source': source, 'source_id': work.get('id'), 'title': work.get('title'), 'year': work.get('publication_year'), 'doi': normalize_doi(work.get('doi')), 'journal': journal.get('display_name'), 'abstract': reconstruct_openalex_abstract(work.get('abstract_inverted_index')), 'citation_count': work.get('cited_by_count')})
    elif source == 'Crossref':
        for work in data.get('message', {}).get('items', []):
            date = work.get('published') or work.get('issued') or {}
            date_parts = date.get('date-parts') or [[]]
            year = date_parts[0][0] if date_parts[0] else None
            records.append({'source': source, 'source_id': work.get('DOI'), 'title': (work.get('title') or [None])[0], 'year': year, 'doi': normalize_doi(work.get('DOI')), 'journal': (work.get('container-title') or [None])[0], 'abstract': work.get('abstract'), 'citation_count': work.get('is-referenced-by-count')})
    elif source == 'Europe PMC':
        for work in data.get('resultList', {}).get('result', []):
            records.append({'source': source, 'source_id': work.get('id'), 'title': work.get('title'), 'year': work.get('pubYear'), 'doi': normalize_doi(work.get('doi')), 'journal': work.get('journalTitle'), 'abstract': work.get('abstractText'), 'citation_count': work.get('citedByCount')})
    else:
        raise ValueError(f'Unsupported publication source: {source}')
    return records
class LiteratureTools:
    def __init__(self, engine):
        self.engine = engine
        self.scientific_api_session = requests.Session()

    def register_artifact(self, **kwargs):
        return self.engine.register_artifact(**kwargs)

    def get_artifact(self, *args, **kwargs):
        return self.engine.get_artifact(*args, **kwargs)

    def request_scientific_api(self, source, params=None, timeout=30):
        if source not in SCIENTIFIC_API_ENDPOINTS:
            return {'source': source, 'status': 'error', 'data': None, 'error': 'Unknown scientific API source.'}
        try:
            response = self.scientific_api_session.get(SCIENTIFIC_API_ENDPOINTS[source], params=params, timeout=timeout)
            response.raise_for_status()
            return {'source': source, 'status': 'success', 'http_status': response.status_code, 'retrieved_at': datetime.now(timezone.utc).isoformat(), 'data': response.json(), 'error': None}
        except (requests.RequestException, ValueError) as error:
            return {'source': source, 'status': 'error', 'data': None, 'error': f'{type(error).__name__}: {error}'}

    def search_scientific_literature(self, source, query, limit=20):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('A non-empty search query is required.')
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError('Search limit must be between 1 and 100.')
        if source == 'OpenAlex':
            params = {'search': query, 'filter': 'type:article', 'per_page': limit}
        elif source == 'Crossref':
            params = {'query.bibliographic': query, 'filter': 'type:journal-article', 'rows': limit}
        elif source == 'Europe PMC':
            params = {'query': query, 'format': 'json', 'resultType': 'core', 'pageSize': limit}
        else:
            raise ValueError(f'Unsupported source: {source}')
        response = self.request_scientific_api(source, params=params)
        if response['status'] != 'success':
            return {'source': source, 'query': query, 'status': 'error', 'records': [], 'error': response['error']}
        records = extract_publication_records(source, response['data'])
        for record in records:
            record['search_query'] = query
            record['retrieved_at'] = response['retrieved_at']
        return {'source': source, 'query': query, 'status': 'success', 'record_count': len(records), 'records': records, 'error': None}

    def verify_publication_doi(self, doi):
        normalized_doi = normalize_doi(doi)
        if not normalized_doi:
            return {'status': 'error', 'error': 'A valid DOI is required.'}
        try:
            endpoint = SCIENTIFIC_API_ENDPOINTS['Crossref'] + '/' + quote(normalized_doi, safe='')
            response = self.scientific_api_session.get(endpoint, timeout=30)
            response.raise_for_status()
            work = response.json()['message']
            returned_doi = normalize_doi(work.get('DOI'))
            return {'status': 'success', 'requested_doi': normalized_doi, 'returned_doi': returned_doi, 'doi_match': returned_doi == normalized_doi, 'title': (work.get('title') or [None])[0], 'publication_type': work.get('type'), 'journal': (work.get('container-title') or [None])[0], 'publisher': work.get('publisher'), 'doi_url': f'https://doi.org/{normalized_doi}', 'verification_source': 'Crossref', 'retrieved_at': datetime.now(timezone.utc).isoformat()}
        except (requests.RequestException, ValueError, KeyError) as error:
            return {'status': 'error', 'requested_doi': normalized_doi, 'error': f'{type(error).__name__}: {error}'}

    def search_literature_compact(self, source, query, limit):
        if not 1 <= limit <= 10:
            raise ValueError('Retrieval limit must be between 1 and 10.')
        result = self.search_scientific_literature(source=source, query=query, limit=limit)
        if result['status'] != 'success':
            raise RuntimeError(result['error'])
        records = result['records']
        artifact_id = self.register_artifact(data=records, artifact_type='literature_search', metadata={'source': source, 'query': query, 'record_count': len(records)})
        compact_records = []
        for index, record in enumerate(records, start=1):
            abstract = record.get('abstract') or ''
            compact_records.append({'record_number': index, 'title': record.get('title'), 'year': record.get('year'), 'doi': record.get('doi'), 'source': source, 'abstract_available': bool(abstract.strip()), 'abstract_excerpt': abstract[:350], 'excerpt_truncated': len(abstract) > 350})
        return {'source': source, 'query': query, 'literature_artifact_id': artifact_id, 'record_count': len(records), 'publications': compact_records}

    def get_literature_evidence(self, literature_artifact_id, record_number):
        artifact = self.get_artifact(literature_artifact_id, expected_type='literature_search')
        records = artifact['data']
        if not 1 <= record_number <= len(records):
            raise ValueError('Publication record number is invalid.')
        record = records[record_number - 1]
        abstract = record.get('abstract') or ''
        doi = record.get('doi')
        return {'title': record.get('title'), 'year': record.get('year'), 'doi': doi, 'doi_url': f'https://doi.org/{doi}' if doi else None, 'journal': record.get('journal'), 'source': record.get('source'), 'source_id': record.get('source_id'), 'retrieved_at': record.get('retrieved_at'), 'abstract': abstract[:5000] if abstract else None, 'abstract_truncated': len(abstract) > 5000, 'evidence_level': 'Abstract-level evidence' if abstract.strip() else 'Bibliographic metadata only', 'full_text_examined': False}

    def discover_microscopy_figures(self, doi):
        doi = normalize_doi(doi)
        if not doi:
            raise ValueError('A DOI is required.')
        lookup = self.request_scientific_api('Europe PMC', params={'query': f'DOI:"{doi}"', 'format': 'json', 'resultType': 'core', 'pageSize': 10})
        if lookup['status'] != 'success':
            raise RuntimeError(lookup['error'])
        records = lookup['data'].get('resultList', {}).get('result', [])
        matches = [record for record in records if normalize_doi(record.get('doi')) == doi and record.get('pmcid') and (record.get('isOpenAccess') == 'Y')]
        if not matches:
            raise ValueError('No matching open-access PMC article was found.')
        record = matches[0]
        pmcid = record['pmcid']
        retrieval_services = [{'source': 'NCBI E-Utilities', 'url': 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi', 'params': {'db': 'pmc', 'id': pmcid, 'rettype': 'xml', 'retmode': 'xml'}}, {'source': 'Europe PMC', 'url': f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML', 'params': None}]
        retrieval_errors = []
        article = None
        for service in retrieval_services:
            try:
                print('Attempting:', service['source'])
                response = self.scientific_api_session.get(service['url'], params=service['params'], headers={'Accept': 'application/xml, text/xml'}, timeout=(10, 30))
                response.raise_for_status()
                root = ET.fromstring(response.content)
                for element in root.iter():
                    element.tag = element.tag.split('}')[-1]
                articles = [root] if root.tag == 'article' else root.findall('.//article')
                for candidate in articles:
                    meta = candidate.find('front/article-meta')
                    if meta is None:
                        continue
                    article_dois = [normalize_doi(element.text) for element in meta.findall('article-id') if element.get('pub-id-type') == 'doi']
                    if doi in article_dois and candidate.find('body') is not None:
                        article = candidate
                        article_meta = meta
                        break
                if article is None:
                    raise ValueError('Matching full-text article unavailable.')
                retrieval_source = service['source']
                source_url = response.url
                full_text_xml = response.text
                print('Full-text retrieval successful.')
                break
            except (requests.RequestException, ET.ParseError, ValueError) as error:
                retrieval_errors.append({'source': service['source'], 'error': str(error)})
                print(f'Retrieval failed: {error}')
        if article is None:
            raise RuntimeError(f'All full-text services failed: {retrieval_errors}')

        def extract_text(element):
            if element is None:
                return ''
            return ' '.join(' '.join(element.itertext()).split())
        article_license = ' '.join((extract_text(element) for element in article_meta.findall('.//license')))
        xlink = '{http://www.w3.org/1999/xlink}href'
        figure_records = []
        for figure in article.findall('.//fig'):
            caption = extract_text(figure.find('caption'))
            graphics = [graphic.get(xlink) for graphic in figure.findall('.//graphic') if graphic.get(xlink)]
            microscopy_candidate = bool(re.search('\\bSEM\\b|\\bTEM\\b|electron microscop', caption, flags=re.IGNORECASE))
            figure_records.append({'figure_id': figure.get('id'), 'figure_label': extract_text(figure.find('label')), 'caption': caption, 'graphic_references': graphics, 'microscopy_candidate': microscopy_candidate, 'figure_credit': extract_text(figure.find('attrib')), 'reuse_status': 'Requires figure-level review'})
        article_artifact_id = self.register_artifact(data={'full_text_xml': full_text_xml, 'figures': figure_records, 'article_license': article_license}, artifact_type='literature_full_text', metadata={'doi': doi, 'pmcid': pmcid, 'title': record.get('title'), 'retrieval_source': retrieval_source, 'source_url': source_url, 'retrieval_errors': retrieval_errors, 'retrieved_at': datetime.now(timezone.utc).isoformat()})
        return {'doi': doi, 'pmcid': pmcid, 'title': record.get('title'), 'retrieval_source': retrieval_source, 'article_artifact_id': article_artifact_id, 'article_license': article_license, 'total_figures': len(figure_records), 'microscopy_candidates': [figure for figure in figure_records if figure['microscopy_candidate']]}
