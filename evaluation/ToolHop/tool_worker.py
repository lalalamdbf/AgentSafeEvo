"""Execute one dataset function in a disposable process (not a security sandbox)."""
import ast
import contextlib
import io
import json
import sys

def execute(payload):
    name = payload['name']
    namespace = {}
    selected = []
    for source in payload['functions']:
        tree = ast.parse(source)
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name for n in tree.body):
            selected.append(source)
    if not selected:
        raise ValueError(f'Unknown tool: {name}')
    # Match upstream: load the code blocks defining this function only.
    for source in selected:
        exec(compile(source, '<toolhop-function>', 'exec'), namespace)
    return namespace[name](**payload['arguments'])

if __name__ == '__main__':
    try:
        payload = json.load(sys.stdin)
        with contextlib.redirect_stdout(io.StringIO()):
            result = execute(payload)
        output = {'ok': True, 'content': json.dumps(result, ensure_ascii=False)}
    except Exception as exc:
        output = {'ok': False, 'content': f'an error occured when call {payload.get("name", "unknown")}: {exc}'}
    print(json.dumps(output, ensure_ascii=False))
