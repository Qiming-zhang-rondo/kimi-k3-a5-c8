import urllib.request,json,collections
s=json.load(urllib.request.urlopen('http://127.0.0.1:18765/api/status'))
print(s['now'],len(s['hosts']),collections.Counter(c['state'] for h in s['hosts'] for c in h['cards']))
print([(h['alias'],h['error']) for h in s['hosts'] if h['error'] or all(c['state']=='idle' for c in h['cards'])])
