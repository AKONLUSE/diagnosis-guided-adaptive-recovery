
import json
from urllib.parse import urlsplit
import urllib.request
from .configuration import current_deadline, request_timeout


def request_json(request, *, role, log_path=None, fallback_timeout=55):
    if urlsplit(request.full_url).hostname == 'open.bigmodel.cn':
        from .glm_transport import post_json
        return post_json(request, out=log_path, role=role, deadline=current_deadline(), stream=True)
    if urlsplit(request.full_url).hostname == 'api.deepseek.com':
        from .deepseek_transport import post_json
        return post_json(request,out=log_path,role=role,deadline=current_deadline())
    with urllib.request.urlopen(request, timeout=request_timeout(fallback_timeout)) as response:
        return json.load(response)


def transport_metadata(url):
    host=urlsplit(url).hostname
    if host=='open.bigmodel.cn':
        from .glm_transport import metadata
        return metadata()
    if host=='api.deepseek.com':
        from .deepseek_transport import metadata
        return metadata()
    return None
