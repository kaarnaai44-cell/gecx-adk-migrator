"""Conservative, syntax-based adaptation of exported Python function tools."""
import ast


def adapt_python_tool(source, name):
    """Return adapted source, or raise ValueError when manual porting is required.

    Only the implicit ``context.state`` API is adapted. Unknown context APIs,
    ambiguous definitions and existing context arguments require manual review.
    Exported code is parsed and compiled, never executed by the converter.
    """
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == name]
    if len(functions) != 1:
        raise ValueError(f"expected one top-level function {name!r}")
    fn = functions[0]
    if any(arg.arg in {"context", "tool_context"} for arg in
           [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]):
        raise ValueError("existing context parameter requires manual adaptation")

    class Adapt(ast.NodeTransformer):
        used = False

        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "context" and node.attr == "state":
                self.used = True
                return ast.copy_location(ast.Attribute(value=ast.Name(id="tool_context", ctx=ast.Load()),
                                                       attr="state", ctx=node.ctx), node)
            return self.generic_visit(node)

    adapter = Adapt()
    adapter.visit(fn)
    if any(isinstance(node, ast.Name) and node.id == "context" for node in ast.walk(tree)):
        raise ValueError("unsupported context usage requires manual adaptation")
    if adapter.used:
        fn.args.kwonlyargs.append(ast.arg(arg="tool_context", annotation=ast.Name(id="ToolContext", ctx=ast.Load())))
        fn.args.kw_defaults.append(None)
        # Insert after a module docstring and future imports.
        index = int(bool(tree.body and isinstance(tree.body[0], ast.Expr) and
                         isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str)))
        while index < len(tree.body) and isinstance(tree.body[index], ast.ImportFrom) and tree.body[index].module == "__future__":
            index += 1
        tree.body.insert(index, ast.ImportFrom(module="google.adk.tools", names=[ast.alias(name="ToolContext")], level=0))
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree) + "\n"
    compile(result, "<adapted tool>", "exec")
    return result
