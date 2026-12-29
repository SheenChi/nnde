import unittest
from nnde.source_flow import graph
from nnde.repository import discover


def sample(keys, source, declared=()):
    data = dict(
        repo="abc/def",
        id="abc/def",
        file="a.pt",
        format="zip",
        revision="a" * 40,
        audit=[],
        weights={p + ".weight": dict(shape=[4, 4], dtype="F32") for p in keys},
    )
    return graph(
        data,
        {"https://huggingface.co/abc/def/raw/main/a.py": ("a.py", source)},
        declared,
    )


class Sources(unittest.TestCase):
    def test_alias_rename_no_exec(self):
        src = """raise RuntimeError("never evaluated")
class A:
 def helper(self,f,z):
  return f(z)
 def forward(self,x,flag):
  h=self.helper(self.inlet,x)
  if flag: y=self.left(h)
  else: y=self.right(h)
  return self.end(y)
"""
        keys = ["right", "left", "end", "inlet", "unused"]

        def check(keys, src):
            doc = sample(keys, src)
            events = doc["events"]
            self.assertEqual(
                [[int(k.split(":")[0]) for k in e["inputs"]] for e in events],
                [[], [], [0], [2], [2], [3, 4], [5]],
            )
            self.assertEqual(events[5]["alternatives"], [["3:0"], ["4:0"]])
            self.assertEqual(events[4]["guards"], ["not flag"])
            self.assertEqual(doc["hf"]["analysis"]["uncalled"], 1)
            self.assertEqual(doc["results"], ["6:0"])

        check(keys, src)
        for i, k in enumerate(keys):
            src = src.replace(k, "z" + str(i))
        check(["z" + str(i) for i in reversed(range(len(keys)))], src)

    def test_indexed_layers_and_parallel(self):
        src = """class N:
 def forward(self,x):
  for i in range(len(self.stream)):
   x=self.stream[i](x)
  return cat([f(x) for f in self.forks])
"""
        d = sample(
            ["outer.stream.1", "outer.forks.1", "outer.stream.0", "outer.forks.0"], src
        )
        self.assertEqual(
            [e["inputs"] for e in d["events"]],
            [[], ["0:0"], ["1:0"], ["2:0"], ["2:0"], ["3:0", "4:0"]],
        )
        self.assertEqual(d["hf"]["analysis"]["prefix"], "outer")

    def test_inheritance(self):
        d = sample(
            ["a.u", "a.v", "a.w", "z"],
            """class B:
 def forward(self,x):return self.v(self.u(x))
class C(B):
 def forward(self,x):return self.w(super().forward(x))
class N:
 def __init__(self):self.a=C()
 def forward(self,x):return self.z(self.a(x))
""",
        )
        self.assertEqual([e["op"] for e in d["events"]], ["x", "u", "v", "w", "z"])

    def test_no_guess_or_ambiguous(self):
        for src in (
            "",
            "invalid !",
            """class A:
 def forward(self,x):return self.f(self.g(x))
class B:
 def forward(self,x):return self.g(self.f(x))
""",
        ):
            d = sample(["f", "g"], src)
            self.assertTrue(d["hf"]["inventory"])
            self.assertEqual(d["results"], [])
            self.assertFalse(any(e["inputs"] for e in d["events"]))

    def test_safe_discovery(self):
        data = dict(repo="abc/def", file="foo/a.pt", revision="a" * 40, audit=[])

        def fetch(url, limit):
            self.assertTrue(
                url.startswith("https://huggingface.co/abc/def/raw/" + "a" * 40 + "/")
            )
            if url.endswith(".md"):
                return "[external](https://invalid.invalid/other/path)"
            if url.endswith(".toml"):
                return "target='abc.models.Net'"
            return "class Net:\n def forward(self,x):return self.out(x)"

        docs, declared, _ = discover(
            data, ["foo/config.toml", "README.md", "../bad.py", "valid.py"], fetch=fetch
        )
        self.assertEqual(len(docs), 1)
        self.assertIn("abc.models.Net", declared)

    def test_config_constrains_entry(self):
        from nnde.source_semantics import entries

        src = """class Wrong:
 def forward(self,x):return self.one(self.two(x))
class Actual:
 def forward(self,x):return self.two(self.one(x))
"""
        decl = entries(
            {
                "config.json": '{"architectures":["Actual"],"auto_map":{"AutoConfig":"z.Config","AutoModel":"a.Actual"}}'
            }
        )
        self.assertEqual(decl, {"a.Actual"})
        d = sample(["one", "two"], src, decl)
        self.assertEqual(d["hf"]["analysis"]["entry"], "a.Actual.forward")
        self.assertEqual(d["events"][1]["op"], "one")
        self.assertTrue(sample(["one", "two"], src, {"a.Missing"})["hf"]["inventory"])
        self.assertTrue(
            sample(["one", "two"], src, {"a.Actual", "a.Wrong"})["hf"]["inventory"]
        )
        self.assertTrue(
            sample(
                ["one", "two"],
                src,
                entries(
                    {
                        "config.json": '{"architectures":["Wrong"],"auto_map":{"AutoModel":"a.Actual"}}'
                    }
                ),
            )["hf"]["inventory"]
        )

    def test_dynamic_bound_and_reverse(self):
        src = """class Shell:
 def __init__(self,k):
  self.steps=k
  self.cells=nn.ModuleList([Unit() for _ in range(k)])
 def forward(self,x):
  x=self.pre(x)
  for j in range(self.steps):
   x=self.cells[j](x)
  return self.post(x)
"""
        for group in ("cells", "alternate"):
            keys = ["post", group + ".2", "pre", group + ".0", group + ".1"]
            for bounds, order in [
                ("self.steps", ["0", "1", "2"]),
                ("2,-1,-1", ["2", "1", "0"]),
            ]:
                d = sample(
                    keys,
                    src.replace("cells", group).replace(
                        "range(self.steps)", f"range({bounds})"
                    ),
                )
                self.assertEqual(
                    [e["op"] for e in d["events"]], ["x", "pre", *order, "post"]
                )
                self.assertEqual(
                    [e["inputs"] for e in d["events"][1:]],
                    [[str(i) + ":0"] for i in range(5)],
                )

    def test_unknown_writes_cut_only_changed_values(self):
        for body in [
            "for i in range(n): y=self.cells[i](y)",
            "while n: y=self.pre(y)",
            "y=self.cells[n](y)",
            "for i in range(n): y+=x",
        ]:
            d = sample(
                ["pre", "post", "cells.0", "cells.1", "skip"],
                f"""class Shell:
 def forward(self,x,n):
  y=self.pre(x)
  {body}
  return self.post(y),self.skip(x)
""",
            )
            events = d["events"]
            pos = next(i for i, e in enumerate(events) if e.get("gap"))
            self.assertFalse(events[pos]["inputs"])
            self.assertEqual(events[-2]["inputs"], [str(pos) + ":0"])
            self.assertEqual(events[-1]["inputs"], ["0:0"])

    def test_sparse_sequential_and_parameter_access(self):
        d = sample(
            ["path.2", "path.0", "last"],
            """class Layer:
 def __init__(self):
  self.path=nn.Sequential(First(), nn.ReLU(), Second())
 def forward(self,x):return self.last(self.path(x))
""",
        )
        self.assertEqual(
            [e["op"] for e in d["events"]], ["x", "0", "ReLU", "2", "last"]
        )
        d = sample(
            ["one", "two"],
            """class Matrix:
 def forward(self,x):
  z=x@self.params['one.weight']
  return z@self.params['two.weight']
""",
        )
        self.assertEqual(
            [e["op"] for e in d["events"]],
            ["x", "one.weight", "MatMult", "two.weight", "MatMult"],
        )
        self.assertEqual(d["events"][-1]["inputs"], ["2:0", "3:0"])

    def test_unrelated_members_do_not_bind(self):
        d = sample(
            ["a", "b", "c.0", "c.1", "c.2", "c.3"],
            """class Weak:
 def forward(self,x):return self.b(self.a(x))
""",
        )
        self.assertTrue(d["hf"]["inventory"])
