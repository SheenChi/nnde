import unittest
from test_source_flow import sample
from nnde.comparison import project, compare


class Iteration(unittest.TestCase):
    def test_zip_skips(self):
        keys = ["stem", "end", "a.0", "a.1", "b.0", "b.1", "z.0", "z.1"]
        for form in ("reversed(t)", "t[::-1]", "t"):
            src = """class Novel:
 def forward(self,x):
  t=[]
  x=self.stem(x)
  for f,g in zip(self.a,self.b):
   x=f(x)
   t.append(x)
   x=g(x)
  REVERSE
  for i,(u,y) in enumerate(zip(self.z,SKIPS)):
   x=u(x)+y
  return self.end(x)
""".replace("SKIPS", form).replace("REVERSE", "t.reverse()" if form == "t" else "")
            d = sample(keys, src)
            self.assertEqual(d["hf"]["analysis"]["loops"][0]["containers"], ["a", "b"])
            edges, _ = project(d)
            self.assertIn(("a.1#1", "z.1#1"), edges)
            self.assertNotIn(("a.0#1", "z.1#1"), edges)
            self.assertIn(("a.0#1", "end#1"), edges)
            self.assertIn(("b.1#1", "z.0#1"), edges)

    def test_shortest_strict_and_sparse(self):
        src = """class Novel:
 def forward(self,x):
  for f,g in zip(self.foo,self.bar):
   x=g(f(x))
  return self.out(x)
"""
        keys = ["foo.0", "foo.1", "bar.0", "out"]
        d = sample(keys, src)
        self.assertEqual(
            [e.get("modulePath") for e in d["events"]], [None, "foo.0", "bar.0", "out"]
        )
        src = src.replace(
            "  for f,g in zip(self.foo", "  x=self.stem(x)\n  for f,g in zip(self.foo"
        )
        for d in [
            sample(keys + ["stem"], src.replace("self.bar)", "self.bar,strict=True)")),
            sample(["stem", "foo.1", "bar.0", "out"], src),
        ]:
            self.assertTrue(d["hf"]["analysis"]["gaps"])
            self.assertNotIn(("$in0#1", "out#1"), project(d)[0])

    def test_parameterless_list(self):
        d = sample(
            ["l.0", "l.1", "l.2", "tail"],
            """class Novel:
 def __init__(self):
  self.fn=nn.ModuleList([nn.ReLU(), nn.GELU(), nn.Identity()])
 def forward(self,x):
  for op,f in zip(self.l,self.fn):
   x=f(op(x))
  return self.tail(F.avg_pool2d(x,2).flatten(1))
""",
        )
        self.assertEqual(
            [e["moduleType"] for e in d["events"] if e.get("parameterless")],
            ["ReLU", "GELU", "Identity"],
        )
        self.assertEqual(
            [e["op"] for e in d["events"] if e.get("functional")],
            ["avg_pool2d", "flatten"],
        )

    def test_multiple_ranges_and_comprehension(self):
        d = sample(
            ["a.0", "a.1", "b.0", "b.1", "out"],
            """class Q:
 def forward(self,x):
  for i in range(2):
   x=self.a[i](x)+self.b[i](x)
  ys=[a(b(x)) for a,b in zip(self.a,reversed(self.b))]
  return self.out(torch.cat(ys))
""",
        )
        self.assertEqual(d["hf"]["analysis"]["loops"][0]["containers"], ["a", "b"])
        edges, _ = project(d)
        self.assertIn(("b.1#2", "a.0#2"), edges)
        self.assertIn(("b.0#2", "a.1#2"), edges)

    def test_errors_include_absent_nodes(self):
        d = sample(
            ["a", "b"],
            """class Q:
 def forward(self,x):return self.b(self.a(x))
""",
        )
        report = compare(
            d,
            dict(
                edges=[
                    ("$in0#1", "a#1"),
                    ("a#1", "unknown#1"),
                    ("unknown#1", "b#1"),
                    ("b#1", "$out0#1"),
                ]
            ),
        )
        self.assertEqual([report[k] for k in ("tp", "fp", "fn")], [2, 1, 2])
        self.assertEqual(report["wrong"], 1 / 3)
        self.assertEqual(report["missed"], 0.5)
