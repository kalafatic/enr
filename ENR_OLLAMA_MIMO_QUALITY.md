# ENR vs Ollama vs MIMO — Quality and Correctness

**Date:** 2026-12-17  
**Mode:** Implementation-free benchmark; no production source modified.  
**Raw responses:** `ENR_OLLAMA_MIMO_BENCHMARK.json` (`E_quality`).

All prompts use identical messages/options where the engine supports them: temperature 0, seed 42, top_p 0.9, top_k 40, repeat_penalty 1.0, max output tokens 384, context 4096, no explicit stop strings (template EOS only). Prompt token counts, exact generated text, stop/EOS positions, JSON parsing, exact extraction and Java compilation are recorded per prompt; exact raw outputs are listed at the end of each model section.


## LLAMA quality results

### LLAMA — OLLAMA: 17/20 objective checks passed

Failed checks: extract_csv, math_apples, code_trace

| Prompt | Check | EOS/stop position (eval tokens) | Finish reason | Normalized output (truncated) | Error |
|---|---|---|---|---|---|
| exact_paris | PASS | 2 | stop | Paris |  |
| exact_gold | PASS | 2 | stop | Au |  |
| exact_leap | PASS | 2 | stop | 366 |  |
| extract_kv | PASS | 14 | stop | name: Dr. Elena Rostova; role: Lead Architect |  |
| extract_csv | FAIL | 18 | stop | The values are:  ALPHA,17,BETA,42,GAMMA,9 |  |
| json_object | PASS | 15 | stop | {"name":"enr","type":"engine","count":3} |  |
| json_array | PASS | 16 | stop | [1, 2, 3, 4, 5] |  |
| math_apples | FAIL | 3 | stop | $9 |  |
| math_mul | PASS | 2 | stop | 391 |  |
| math_linear | PASS | 2 | stop | 12 |  |
| java_reverse | PASS | 83 | stop | ```java public static String reverse(String s) {     char[] arr = s.toCharArray();     int left = 0;     int right = arr.length - 1;     while (left < right) {         char temp =  |  |
| java_debug | PASS | 51 | stop | ```java public static int sum(int[] a) {     int s = 0;     for (int i = 0; i < a.length; i++) {         s += a[i];     }     return s; } ``` |  |
| java_fib | PASS | 48 | stop | ```java public static int fib(int n) {     if (n <= 1) {         return n;     } else {         return fib(n - 1) + fib(n - 2);     } } ``` |  |
| code_trace | FAIL | 2 | stop | 15 |  |
| logic_cats | PASS | 3 | stop | No. |  |
| logic_square | PASS | 3 | stop | Yes. |  |
| instruction_primes | PASS | 12 | stop | - 3 - 5 - 7 |  |
| stop_exact | PASS | 2 | stop | STOP |  |
| longcontext_retrieval | PASS | 7 | stop | COBALT-2749 |  |
| longcontext_extraction | PASS | 7 | stop | ZEBRA-8317 |  |
### LLAMA — ENR: 17/20 objective checks passed

Failed checks: extract_csv, math_apples, code_trace

| Prompt | Check | EOS/stop position (eval tokens) | Finish reason | Normalized output (truncated) | Error |
|---|---|---|---|---|---|
| exact_paris | PASS | 2 | stop | Paris |  |
| exact_gold | PASS | 2 | stop | Au |  |
| exact_leap | PASS | 2 | stop | 366 |  |
| extract_kv | PASS | 14 | stop | name: Dr. Elena Rostova; role: Lead Architect |  |
| extract_csv | FAIL | 12 | stop | The values are: ALPHA, BETA, GAMMA |  |
| json_object | PASS | 20 | stop | {"name": "enr", "type": "engine", "count": 3} |  |
| json_array | PASS | 16 | stop | [1, 2, 3, 4, 5] |  |
| math_apples | FAIL | 3 | stop | $9 |  |
| math_mul | PASS | 2 | stop | 391 |  |
| math_linear | PASS | 2 | stop | 12 |  |
| java_reverse | PASS | 83 | stop | ```java public static String reverse(String s) {     char[] arr = s.toCharArray();     int left = 0;     int right = arr.length - 1;     while (left < right) {         char temp =  |  |
| java_debug | PASS | 51 | stop | ```java public static int sum(int[] a) {     int s = 0;     for (int i = 0; i < a.length; i++) {         s += a[i];     }     return s; } ``` |  |
| java_fib | PASS | 40 | stop | ```java public static int fib(int n) {     if (n <= 1) return n;     return fib(n - 1) + fib(n - 2); } ``` |  |
| code_trace | FAIL | 2 | stop | 15 |  |
| logic_cats | PASS | 3 | stop | No. |  |
| logic_square | PASS | 3 | stop | Yes. |  |
| instruction_primes | PASS | 12 | stop | - 3 - 5 - 7 |  |
| stop_exact | PASS | 2 | stop | STOP |  |
| longcontext_retrieval | PASS | 7 | stop | COBALT-2749 |  |
| longcontext_extraction | PASS | 7 | stop | ZEBRA-8317 |  |

Divergences (3):

- `extract_csv`: ENR pass=False, Ollama pass=False; ENR=`The values are: ALPHA, BETA, GAMMA`; Ollama=`The values are:

ALPHA,17,BETA,42,GAMMA,9`
- `json_object`: ENR pass=True, Ollama pass=True; ENR=`{"name": "enr", "type": "engine", "count": 3}`; Ollama=`{"name":"enr","type":"engine","count":3}`
- `java_fib`: ENR pass=True, Ollama pass=True; ENR=````java
public static int fib(int n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}
````; Ollama=````java
public static int fib(int n) {
    if (n <= 1) {
        return n;
    } else {
        return fib(n - 1) + fib(n - 2);
    }
}
````

### LLAMA — exact raw output records

**OLLAMA**

- `exact_paris`: raw_content="Paris"; normalized="Paris"; eval_tokens=2; prompt_tokens=39; finish=stop; error=null
- `exact_gold`: raw_content="Au"; normalized="Au"; eval_tokens=2; prompt_tokens=39; finish=stop; error=null
- `exact_leap`: raw_content="366"; normalized="366"; eval_tokens=2; prompt_tokens=40; finish=stop; error=null
- `extract_kv`: raw_content="name: Dr. Elena Rostova; role: Lead Architect"; normalized="name: Dr. Elena Rostova; role: Lead Architect"; eval_tokens=14; prompt_tokens=58; finish=stop; error=null
- `extract_csv`: raw_content="The values are:\n\nALPHA,17,BETA,42,GAMMA,9"; normalized="The values are:\n\nALPHA,17,BETA,42,GAMMA,9"; eval_tokens=18; prompt_tokens=52; finish=stop; error=null
- `json_object`: raw_content="{\"name\":\"enr\",\"type\":\"engine\",\"count\":3}"; normalized="{\"name\":\"enr\",\"type\":\"engine\",\"count\":3}"; eval_tokens=15; prompt_tokens=67; finish=stop; error=null
- `json_array`: raw_content="[1, 2, 3, 4, 5]"; normalized="[1, 2, 3, 4, 5]"; eval_tokens=16; prompt_tokens=46; finish=stop; error=null
- `math_apples`: raw_content="$9"; normalized="$9"; eval_tokens=3; prompt_tokens=58; finish=stop; error=null
- `math_mul`: raw_content="391"; normalized="391"; eval_tokens=2; prompt_tokens=40; finish=stop; error=null
- `math_linear`: raw_content="12"; normalized="12"; eval_tokens=2; prompt_tokens=44; finish=stop; error=null
- `java_reverse`: raw_content="```java\npublic static String reverse(String s) {\n    char[] arr = s.toCharArray();\n    int left = 0;\n    int right = arr.length - 1;\n    while (left < right) {\n        char temp = arr[left];\n        arr[left] = arr[right];\n        arr[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(arr);\n}\n```"; normalized="```java\npublic static String reverse(String s) {\n    char[] arr = s.toCharArray();\n    int left = 0;\n    int right = arr.length - 1;\n    while (left < right) {\n        char temp = arr[left];\n        arr[left] = arr[right];\n        arr[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(arr);\n}\n```"; eval_tokens=83; prompt_tokens=57; finish=stop; error=null
- `java_debug`: raw_content="```java\npublic static int sum(int[] a) {\n    int s = 0;\n    for (int i = 0; i < a.length; i++) {\n        s += a[i];\n    }\n    return s;\n}\n```"; normalized="```java\npublic static int sum(int[] a) {\n    int s = 0;\n    for (int i = 0; i < a.length; i++) {\n        s += a[i];\n    }\n    return s;\n}\n```"; eval_tokens=51; prompt_tokens=88; finish=stop; error=null
- `java_fib`: raw_content="```java\npublic static int fib(int n) {\n    if (n <= 1) {\n        return n;\n    } else {\n        return fib(n - 1) + fib(n - 2);\n    }\n}\n```"; normalized="```java\npublic static int fib(int n) {\n    if (n <= 1) {\n        return n;\n    } else {\n        return fib(n - 1) + fib(n - 2);\n    }\n}\n```"; eval_tokens=48; prompt_tokens=55; finish=stop; error=null
- `code_trace`: raw_content="15"; normalized="15"; eval_tokens=2; prompt_tokens=69; finish=stop; error=null
- `logic_cats`: raw_content="No."; normalized="No."; eval_tokens=3; prompt_tokens=51; finish=stop; error=null
- `logic_square`: raw_content="Yes."; normalized="Yes."; eval_tokens=3; prompt_tokens=48; finish=stop; error=null
- `instruction_primes`: raw_content="- 3\n- 5\n- 7"; normalized="- 3\n- 5\n- 7"; eval_tokens=12; prompt_tokens=48; finish=stop; error=null
- `stop_exact`: raw_content="STOP"; normalized="STOP"; eval_tokens=2; prompt_tokens=36; finish=stop; error=null
- `longcontext_retrieval`: raw_content="COBALT-2749"; normalized="COBALT-2749"; eval_tokens=7; prompt_tokens=1043; finish=stop; error=null
- `longcontext_extraction`: raw_content="ZEBRA-8317"; normalized="ZEBRA-8317"; eval_tokens=7; prompt_tokens=1042; finish=stop; error=null
**ENR**

- `exact_paris`: raw_content="Paris"; normalized="Paris"; eval_tokens=2; prompt_tokens=49; finish=stop; error=null
- `exact_gold`: raw_content="Au"; normalized="Au"; eval_tokens=2; prompt_tokens=49; finish=stop; error=null
- `exact_leap`: raw_content="366"; normalized="366"; eval_tokens=2; prompt_tokens=50; finish=stop; error=null
- `extract_kv`: raw_content="name: Dr. Elena Rostova; role: Lead Architect"; normalized="name: Dr. Elena Rostova; role: Lead Architect"; eval_tokens=14; prompt_tokens=68; finish=stop; error=null
- `extract_csv`: raw_content="The values are: ALPHA, BETA, GAMMA"; normalized="The values are: ALPHA, BETA, GAMMA"; eval_tokens=12; prompt_tokens=62; finish=stop; error=null
- `json_object`: raw_content="{\"name\": \"enr\", \"type\": \"engine\", \"count\": 3}"; normalized="{\"name\": \"enr\", \"type\": \"engine\", \"count\": 3}"; eval_tokens=20; prompt_tokens=77; finish=stop; error=null
- `json_array`: raw_content="[1, 2, 3, 4, 5]"; normalized="[1, 2, 3, 4, 5]"; eval_tokens=16; prompt_tokens=56; finish=stop; error=null
- `math_apples`: raw_content="$9"; normalized="$9"; eval_tokens=3; prompt_tokens=68; finish=stop; error=null
- `math_mul`: raw_content="391"; normalized="391"; eval_tokens=2; prompt_tokens=50; finish=stop; error=null
- `math_linear`: raw_content="12"; normalized="12"; eval_tokens=2; prompt_tokens=54; finish=stop; error=null
- `java_reverse`: raw_content="```java\npublic static String reverse(String s) {\n    char[] arr = s.toCharArray();\n    int left = 0;\n    int right = arr.length - 1;\n    while (left < right) {\n        char temp = arr[left];\n        arr[left] = arr[right];\n        arr[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(arr);\n}\n```"; normalized="```java\npublic static String reverse(String s) {\n    char[] arr = s.toCharArray();\n    int left = 0;\n    int right = arr.length - 1;\n    while (left < right) {\n        char temp = arr[left];\n        arr[left] = arr[right];\n        arr[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(arr);\n}\n```"; eval_tokens=83; prompt_tokens=67; finish=stop; error=null
- `java_debug`: raw_content="```java\npublic static int sum(int[] a) {\n    int s = 0;\n    for (int i = 0; i < a.length; i++) {\n        s += a[i];\n    }\n    return s;\n}\n```"; normalized="```java\npublic static int sum(int[] a) {\n    int s = 0;\n    for (int i = 0; i < a.length; i++) {\n        s += a[i];\n    }\n    return s;\n}\n```"; eval_tokens=51; prompt_tokens=98; finish=stop; error=null
- `java_fib`: raw_content="```java\npublic static int fib(int n) {\n    if (n <= 1) return n;\n    return fib(n - 1) + fib(n - 2);\n}\n```"; normalized="```java\npublic static int fib(int n) {\n    if (n <= 1) return n;\n    return fib(n - 1) + fib(n - 2);\n}\n```"; eval_tokens=40; prompt_tokens=65; finish=stop; error=null
- `code_trace`: raw_content="15"; normalized="15"; eval_tokens=2; prompt_tokens=79; finish=stop; error=null
- `logic_cats`: raw_content="No."; normalized="No."; eval_tokens=3; prompt_tokens=61; finish=stop; error=null
- `logic_square`: raw_content="Yes."; normalized="Yes."; eval_tokens=3; prompt_tokens=58; finish=stop; error=null
- `instruction_primes`: raw_content="- 3\n- 5\n- 7"; normalized="- 3\n- 5\n- 7"; eval_tokens=12; prompt_tokens=58; finish=stop; error=null
- `stop_exact`: raw_content="STOP"; normalized="STOP"; eval_tokens=2; prompt_tokens=46; finish=stop; error=null
- `longcontext_retrieval`: raw_content="COBALT-2749"; normalized="COBALT-2749"; eval_tokens=7; prompt_tokens=1053; finish=stop; error=null
- `longcontext_extraction`: raw_content="ZEBRA-8317"; normalized="ZEBRA-8317"; eval_tokens=7; prompt_tokens=1052; finish=stop; error=null

## MIMO quality results

### MIMO — OLLAMA: 19/20 objective checks passed

Failed checks: extract_csv

| Prompt | Check | EOS/stop position (eval tokens) | Finish reason | Normalized output (truncated) | Error |
|---|---|---|---|---|---|
| exact_paris | PASS | 4 | stop | Paris |  |
| exact_gold | PASS | 37 | stop | Au |  |
| exact_leap | PASS | 33 | stop | 366 |  |
| extract_kv | PASS | 16 | stop | name: Dr. Elena Rostova; role: lead architect |  |
| extract_csv | FAIL | 10 | stop | 17,42,9 |  |
| json_object | PASS | 34 | stop | {"name":"enr","type":"engine","count":3} |  |
| json_array | PASS | 14 | stop | [1,2,3,4,5] |  |
| math_apples | PASS | 6 | stop | $16 |  |
| math_mul | PASS | 6 | stop | 391 |  |
| math_linear | PASS | 5 | stop | 12 |  |
| java_reverse | PASS | 115 | stop | ```java public static String reverse(String s) {     if (s == null) {         return null;     }     char[] chars = s.toCharArray();     int left = 0;     int right = chars.length  |  |
| java_debug | PASS | 50 | stop | public static int sum(int[] a) { int s = 0; for (int i = 0; i < a.length; i++) s += a[i]; return s; } |  |
| java_fib | PASS | 65 | stop | ```java public static int fib(int n) {     if (n <= 1) {         return n;     }     return fib(n - 1) + fib(n - 2); } ``` |  |
| code_trace | PASS | 5 | stop | 10 |  |
| logic_cats | PASS | 24 | stop | No. All cats are mammals, and no mammals are reptiles, so cats cannot be reptiles. |  |
| logic_square | PASS | 4 | stop | Yes |  |
| instruction_primes | PASS | 14 | stop | - 2 - 3 - 5 |  |
| stop_exact | PASS | 4 | stop | STOP |  |
| longcontext_retrieval | PASS | 11 | stop | COBALT-2749 |  |
| longcontext_extraction | PASS | 11 | stop | ZEBRA-8317 |  |
### MIMO — ENR: 19/20 objective checks passed

Failed checks: extract_csv

| Prompt | Check | EOS/stop position (eval tokens) | Finish reason | Normalized output (truncated) | Error |
|---|---|---|---|---|---|
| exact_paris | PASS | 4 | stop | Paris |  |
| exact_gold | PASS | 37 | stop | Au |  |
| exact_leap | PASS | 26 | stop | 366 |  |
| extract_kv | PASS | 16 | stop | name: Dr. Elena Rostova; role: lead architect |  |
| extract_csv | FAIL | 10 | stop | 17,42,9 |  |
| json_object | PASS | 17 | stop | {"name":"enr","type":"engine","count":3} |  |
| json_array | PASS | 14 | stop | [1,2,3,4,5] |  |
| math_apples | PASS | 6 | stop | $16 |  |
| math_mul | PASS | 6 | stop | 391 |  |
| math_linear | PASS | 5 | stop | 12 |  |
| java_reverse | PASS | 115 | stop | ```java public static String reverse(String s) {     if (s == null) {         return null;     }     char[] chars = s.toCharArray();     int left = 0;     int right = chars.length  |  |
| java_debug | PASS | 42 | stop | public static int sum(int[] a) { int s = 0; for (int i = 0; i < a.length; i++) s += a[i]; return s; } |  |
| java_fib | PASS | 52 | stop | ```java public static int fib(int n) {     if (n <= 1) {         return n;     }     return fib(n - 1) + fib(n - 2); } ``` |  |
| code_trace | PASS | 5 | stop | 10 |  |
| logic_cats | PASS | 24 | stop | No. All cats are mammals, and no mammals are reptiles, so cats cannot be reptiles. |  |
| logic_square | PASS | 4 | stop | Yes |  |
| instruction_primes | PASS | 14 | stop | - 2 - 3 - 5 |  |
| stop_exact | PASS | 4 | stop | STOP |  |
| longcontext_retrieval | PASS | 11 | stop | COBALT-2749 |  |
| longcontext_extraction | PASS | 11 | stop | ZEBRA-8317 |  |

Divergences (0):

None.


### MIMO — exact raw output records

**OLLAMA**

- `exact_paris`: raw_content="Paris"; normalized="Paris"; eval_tokens=4; prompt_tokens=21; finish=stop; error=null
- `exact_gold`: raw_content="Au"; normalized="Au"; eval_tokens=37; prompt_tokens=21; finish=stop; error=null
- `exact_leap`: raw_content="366"; normalized="366"; eval_tokens=33; prompt_tokens=22; finish=stop; error=null
- `extract_kv`: raw_content="name: Dr. Elena Rostova; role: lead architect"; normalized="name: Dr. Elena Rostova; role: lead architect"; eval_tokens=16; prompt_tokens=40; finish=stop; error=null
- `extract_csv`: raw_content="17,42,9"; normalized="17,42,9"; eval_tokens=10; prompt_tokens=36; finish=stop; error=null
- `json_object`: raw_content="{\"name\":\"enr\",\"type\":\"engine\",\"count\":3}"; normalized="{\"name\":\"enr\",\"type\":\"engine\",\"count\":3}"; eval_tokens=34; prompt_tokens=49; finish=stop; error=null
- `json_array`: raw_content="[1,2,3,4,5]"; normalized="[1,2,3,4,5]"; eval_tokens=14; prompt_tokens=28; finish=stop; error=null
- `math_apples`: raw_content="$16"; normalized="$16"; eval_tokens=6; prompt_tokens=42; finish=stop; error=null
- `math_mul`: raw_content="391"; normalized="391"; eval_tokens=6; prompt_tokens=24; finish=stop; error=null
- `math_linear`: raw_content="12"; normalized="12"; eval_tokens=5; prompt_tokens=27; finish=stop; error=null
- `java_reverse`: raw_content="```java\npublic static String reverse(String s) {\n    if (s == null) {\n        return null;\n    }\n    char[] chars = s.toCharArray();\n    int left = 0;\n    int right = chars.length - 1;\n    while (left < right) {\n        char temp = chars[left];\n        chars[left] = chars[right];\n        chars[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(chars);\n}\n```"; normalized="```java\npublic static String reverse(String s) {\n    if (s == null) {\n        return null;\n    }\n    char[] chars = s.toCharArray();\n    int left = 0;\n    int right = chars.length - 1;\n    while (left < right) {\n        char temp = chars[left];\n        chars[left] = chars[right];\n        chars[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(chars);\n}\n```"; eval_tokens=115; prompt_tokens=39; finish=stop; error=null
- `java_debug`: raw_content="public static int sum(int[] a) { int s = 0; for (int i = 0; i < a.length; i++) s += a[i]; return s; }"; normalized="public static int sum(int[] a) { int s = 0; for (int i = 0; i < a.length; i++) s += a[i]; return s; }"; eval_tokens=50; prompt_tokens=72; finish=stop; error=null
- `java_fib`: raw_content="```java\npublic static int fib(int n) {\n    if (n <= 1) {\n        return n;\n    }\n    return fib(n - 1) + fib(n - 2);\n}\n```"; normalized="```java\npublic static int fib(int n) {\n    if (n <= 1) {\n        return n;\n    }\n    return fib(n - 1) + fib(n - 2);\n}\n```"; eval_tokens=65; prompt_tokens=37; finish=stop; error=null
- `code_trace`: raw_content="10"; normalized="10"; eval_tokens=5; prompt_tokens=51; finish=stop; error=null
- `logic_cats`: raw_content="No. All cats are mammals, and no mammals are reptiles, so cats cannot be reptiles."; normalized="No. All cats are mammals, and no mammals are reptiles, so cats cannot be reptiles."; eval_tokens=24; prompt_tokens=33; finish=stop; error=null
- `logic_square`: raw_content="Yes"; normalized="Yes"; eval_tokens=4; prompt_tokens=30; finish=stop; error=null
- `instruction_primes`: raw_content="- 2\n- 3\n- 5"; normalized="- 2\n- 3\n- 5"; eval_tokens=14; prompt_tokens=31; finish=stop; error=null
- `stop_exact`: raw_content="STOP"; normalized="STOP"; eval_tokens=4; prompt_tokens=18; finish=stop; error=null
- `longcontext_retrieval`: raw_content="COBALT-2749"; normalized="COBALT-2749"; eval_tokens=11; prompt_tokens=1027; finish=stop; error=null
- `longcontext_extraction`: raw_content="ZEBRA-8317"; normalized="ZEBRA-8317"; eval_tokens=11; prompt_tokens=1026; finish=stop; error=null
**ENR**

- `exact_paris`: raw_content="<think></think>Paris"; normalized="Paris"; eval_tokens=4; prompt_tokens=22; finish=stop; error=null
- `exact_gold`: raw_content="<think>The user asks for the chemical symbol for gold. This is a simple factual question. The answer is Au. No need for tools. Reply with only the symbol.</think>Au"; normalized="Au"; eval_tokens=37; prompt_tokens=22; finish=stop; error=null
- `exact_leap`: raw_content="<think>The user asks a simple factual question. No need for tools. Answer: 366.</think>366"; normalized="366"; eval_tokens=26; prompt_tokens=23; finish=stop; error=null
- `extract_kv`: raw_content="<think></think>name: Dr. Elena Rostova; role: lead architect"; normalized="name: Dr. Elena Rostova; role: lead architect"; eval_tokens=16; prompt_tokens=41; finish=stop; error=null
- `extract_csv`: raw_content="<think></think>17,42,9"; normalized="17,42,9"; eval_tokens=10; prompt_tokens=37; finish=stop; error=null
- `json_object`: raw_content="<think></think>{\"name\":\"enr\",\"type\":\"engine\",\"count\":3}"; normalized="{\"name\":\"enr\",\"type\":\"engine\",\"count\":3}"; eval_tokens=17; prompt_tokens=50; finish=stop; error=null
- `json_array`: raw_content="<think></think>[1,2,3,4,5]"; normalized="[1,2,3,4,5]"; eval_tokens=14; prompt_tokens=29; finish=stop; error=null
- `math_apples`: raw_content="<think></think>$16"; normalized="$16"; eval_tokens=6; prompt_tokens=43; finish=stop; error=null
- `math_mul`: raw_content="<think></think>391"; normalized="391"; eval_tokens=6; prompt_tokens=25; finish=stop; error=null
- `math_linear`: raw_content="<think></think>12"; normalized="12"; eval_tokens=5; prompt_tokens=28; finish=stop; error=null
- `java_reverse`: raw_content="<think></think>```java\npublic static String reverse(String s) {\n    if (s == null) {\n        return null;\n    }\n    char[] chars = s.toCharArray();\n    int left = 0;\n    int right = chars.length - 1;\n    while (left < right) {\n        char temp = chars[left];\n        chars[left] = chars[right];\n        chars[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(chars);\n}\n```"; normalized="```java\npublic static String reverse(String s) {\n    if (s == null) {\n        return null;\n    }\n    char[] chars = s.toCharArray();\n    int left = 0;\n    int right = chars.length - 1;\n    while (left < right) {\n        char temp = chars[left];\n        chars[left] = chars[right];\n        chars[right] = temp;\n        left++;\n        right--;\n    }\n    return new String(chars);\n}\n```"; eval_tokens=115; prompt_tokens=40; finish=stop; error=null
- `java_debug`: raw_content="<think></think>public static int sum(int[] a) { int s = 0; for (int i = 0; i < a.length; i++) s += a[i]; return s; }"; normalized="public static int sum(int[] a) { int s = 0; for (int i = 0; i < a.length; i++) s += a[i]; return s; }"; eval_tokens=42; prompt_tokens=73; finish=stop; error=null
- `java_fib`: raw_content="<think></think>```java\npublic static int fib(int n) {\n    if (n <= 1) {\n        return n;\n    }\n    return fib(n - 1) + fib(n - 2);\n}\n```"; normalized="```java\npublic static int fib(int n) {\n    if (n <= 1) {\n        return n;\n    }\n    return fib(n - 1) + fib(n - 2);\n}\n```"; eval_tokens=52; prompt_tokens=38; finish=stop; error=null
- `code_trace`: raw_content="<think></think>10"; normalized="10"; eval_tokens=5; prompt_tokens=52; finish=stop; error=null
- `logic_cats`: raw_content="<think></think>No. All cats are mammals, and no mammals are reptiles, so cats cannot be reptiles."; normalized="No. All cats are mammals, and no mammals are reptiles, so cats cannot be reptiles."; eval_tokens=24; prompt_tokens=34; finish=stop; error=null
- `logic_square`: raw_content="<think></think>Yes"; normalized="Yes"; eval_tokens=4; prompt_tokens=31; finish=stop; error=null
- `instruction_primes`: raw_content="<think></think>- 2\n- 3\n- 5"; normalized="- 2\n- 3\n- 5"; eval_tokens=14; prompt_tokens=32; finish=stop; error=null
- `stop_exact`: raw_content="<think></think>STOP"; normalized="STOP"; eval_tokens=4; prompt_tokens=19; finish=stop; error=null
- `longcontext_retrieval`: raw_content="<think></think>COBALT-2749"; normalized="COBALT-2749"; eval_tokens=11; prompt_tokens=1028; finish=stop; error=null
- `longcontext_extraction`: raw_content="<think></think>ZEBRA-8317"; normalized="ZEBRA-8317"; eval_tokens=11; prompt_tokens=1027; finish=stop; error=null

## Correctness interpretation

Objective checks are based on exact factual answers, exact extraction, parsed JSON structures, code compilation / pattern checks, multi-step answers, and exact long-context retrieval tokens. Text similarity is not used as a correctness metric. Model mistakes shared by both engines are reported as model failures, not as ENR regressions; any engine-only failures or formatting divergences are listed explicitly above and in the divergence list of each model.

- **LLAMA:** ENR 17/20, Ollama 17/20; shared failures: ['code_trace', 'extract_csv', 'math_apples']; ENR-only failures: none; Ollama-only failures: none; divergences=3 (both-pass formatting/content differences: ['json_object', 'java_fib']; both-fail content differences: ['extract_csv']).
- **MIMO:** ENR 19/20, Ollama 19/20; shared failures: ['extract_csv']; ENR-only failures: none; Ollama-only failures: none; divergences=0 (both-pass formatting/content differences: none; both-fail content differences: none).

For Llama both engines compiled the Java methods (`java_reverse`, `java_debug`, `java_fib`), parsed both JSON prompts correctly, and answered both long-context prompts exactly (`COBALT-2749`, `ZEBRA-8317`); the shared `math_apples` and `code_trace` failures are identical model errors in both engines.

For MIMO/Qwen35 both engines passed 19/20 including both long-context retrieval prompts; the sole failure in both engines is the ambiguous `extract_csv` prompt, and there are zero output divergences (normalized outputs identical on all 20 prompts).
