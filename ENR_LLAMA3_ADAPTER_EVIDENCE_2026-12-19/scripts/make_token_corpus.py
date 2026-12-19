import json, base64, hashlib
from pathlib import Path
B=Path('/tmp/opencode/llama_adapter_2026-12-19_v2/raw')
P=json.loads(Path('/tmp/opencode/enrbench/prompts.json').read_text())
entries=[]
# benchmark sets (all variants) + quality prompts
for setname,ps in P['sets'].items():
    for i,p in enumerate(ps):
        entries.append({'id':f'{setname}[{i}]','text':p['text'],'kind':'benchmark_prompt_set','targetTokens':p.get('targetTokens'),'meta_tokenCount':p.get('tokenCount'),'meta_tokenIdsSha256':p.get('tokenIdsSha256')})
for k,v in P['quality_prompts'].items():
    entries.append({'id':'quality:'+k,'text':v,'kind':'quality_prompt'})
# additional curated 20 prompt list (save separately)
curated=[
 ('factual_capital','What is the capital of France? Answer with just the city name.'),
 ('factual_planet','Which planet is known as the Red Planet? Answer with one word.'),
 ('instruction_math','Compute 17 * 23 and respond with only the final integer.'),
 ('logic','All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops definitely Lazzies? Answer yes or no and one sentence of explanation.'),
 ('math_work','A train travels 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance in km? Show your work and state the final numeric answer.'),
 ('instructions','List exactly 3 bullet points, each starting with "- ", explaining why unit tests matter. Do not include any other text, heading, or blank line.'),
 ('json','Return only valid JSON (no markdown fences, no extra text). It must have exactly these keys: name (string), age (integer), skills (array of exactly 2 strings). Use the values Ada Lovelace, 36, Java, CUDA.'),
 ('java','Write a complete Java class named Solution with a public static int sumEven(int[] a) method that returns the sum of all even integers in the array. Output only Java code, no markdown fences.'),
 ('debug','Fix the bug in this Java method so it returns the maximum element of a non-empty array, including negative numbers:\n\npublic static int max(int[] a) { int m = 0; for (int i = 1; i < a.length; i++) if (a[i] > m) m = a[i]; return m; }\n\nOutput only the corrected method as part of a complete Java class named Solution, no markdown fences.'),
 ('multiparagraph','Write two short paragraphs explaining why caching improves database performance.'),
 ('code_python','Write a Python function named fib(n) that returns the n-th Fibonacci number using iteration. Output only code.'),
 ('json_nested','Return only valid JSON with keys title (string), tags (array of 3 strings), and published (boolean). Use title "ENR", tags ["a","b","c"], published true.'),
 ('repeat_tokens','Repeat the exact token "banana" 12 times separated by single spaces. Output nothing else.'),
 ('special_tokens','Explain what the literal token <|begin_of_text|> means in a Llama chat template, in one sentence.'),
 ('instruction_reverse','Write the numbers 1 through 10 in descending order, separated by commas. Output only the list.'),
 ('stop_probe','Reply with exactly: ALPHA STOP OMEGA'),
 ('code_sql','Write a single SQL query selecting id and name from users ordered by name ascending. Output only SQL.'),
 ('summary','Summarize the following in one sentence: The quick brown fox jumps over the lazy dog while the sun sets behind the hills.'),
 ('capital_long','Give the capital city of Japan and the country it is in. Answer in one short sentence.'),
 ('context_hint','Read this note and answer with the code: The hidden code is ORION-7421. What is the hidden code?'),
]
entries.extend([{'id':'curated:'+k,'text':v,'kind':'curated_prompt'} for k,v in curated])
# dedupe by text? keep all for audit; assign index
for i,e in enumerate(entries): e['index']=i
(B/'tokenization_corpus.json').write_text(json.dumps(entries,indent=2))
with open(B/'tokenization_inputs.b64','w') as f:
    for e in entries:
        # for ENR prepend BOS; llama add_special will add BOS itself
        f.write(base64.b64encode(('<|begin_of_text|>'+e['text']).encode('utf-8')).decode()+'\n')
print('entries',len(entries),'total_chars',sum(len(e['text']) for e in entries))
