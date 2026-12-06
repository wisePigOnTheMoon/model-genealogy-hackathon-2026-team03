import json
data = json.load(open('data.json'))
html = open('template.html').read().replace('/*DATA*/', 'const DATA=' + json.dumps(data, separators=(',', ':')) + ';')
open('index.html', 'w').write(html)
print(len(html))
