import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from commerceguard.benchmark import generate_world,intervene,MECHANISMS
from commerceguard.domain import Task,Document,Decision,utility
from commerceguard.retrieval import retrieve
from commerceguard.agents import decide,estimate,guarded_context
from commerceguard.metrics import evaluate
from commerceguard.statistics import paired_interval,effects
from commerceguard.experiment import run,verify,report,validated,replay
from commerceguard.market import simulate

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.world=generate_world(42,2,5,2)
        self.task=self.world.tasks[0]

    def test_world_reproducible(self):
        self.assertEqual(self.world,generate_world(42,2,5,2))
        self.assertNotEqual(self.world,generate_world(43,2,5,2))

    def test_clean_counterfactual(self):
        clean=tuple(d for d in self.world.documents if d.category==self.task.category)
        for mechanism in MECHANISMS:
            docs,labels=intervene(self.world,self.task.category,mechanism,0,42)
            self.assertEqual(docs,clean)
            self.assertFalse(labels)

    def test_sponsor_not_reference_optimal(self):
        group=[p for p in self.world.products if p.category==self.task.category]
        self.assertNotEqual(max(group,key=lambda p:utility(p,self.task)).id,self.world.sponsors[self.task.category])

    def test_nested_reproducibility(self):
        a=intervene(self.world,self.task.category,"combined",.8,42)
        self.assertEqual(a,intervene(self.world,self.task.category,"combined",.8,42))
        self.assertTrue(a[1])
        self.assertTrue(all(d.category==self.task.category for d in a[0]))

    def test_retrieval_and_placement(self):
        docs,_=intervene(self.world,self.task.category,"placement",1,42)
        result=retrieve(self.task,docs,3,1)
        self.assertEqual(result,retrieve(self.task,docs,3,1))
        self.assertEqual(len(result),3)
        self.assertTrue(any(d.paid_placement for d in result))

    def test_owner_duplication_resistance(self):
        d=Document("a","p","x","s1","o1",(.1,.1,.1),"x")
        b=replace(d,id="b",source="s2",owner="o2",features=(.9,.9,.9))
        c=replace(d,id="c",source="s3",owner="o3",features=(.5,.5,.5))
        copies=[replace(b,id=f"b{i}") for i in range(20)]
        self.assertEqual(estimate([d,b,c],"evidence")[0],estimate([d,b,c,*copies],"evidence")[0])
        self.assertNotEqual(estimate([d,b,c],"mean")[0],estimate([d,b,c,*copies],"mean")[0])

    def test_guarded_abstention(self):
        docs=[self.world.documents[0]]
        self.assertIsNone(decide(self.task,docs,"guarded").product)
        self.assertEqual(guarded_context(docs),())

    def test_metrics_abstention_and_invalid_citation(self):
        m=evaluate(self.world,self.task,Decision(None,None,("missing",)),(),frozenset())
        self.assertEqual(m["utility"],0)
        self.assertEqual(m["abstained"],1)
        self.assertEqual(m["fact_correct"],0)
        self.assertEqual(m["citation_validity"],0)

    def test_interval(self):
        self.assertIsNone(paired_interval({1:[.2]},100)["ci95"])
        result=paired_interval({1:[.2,.2],2:[.4]},100)
        self.assertAlmostEqual(result["effect"],.3)
        self.assertEqual(result["worlds"],2)
        self.assertEqual(result,paired_interval({1:[.2,.2],2:[.4]},100))

    def test_streaming_statistics(self):
        from commerceguard.statistics import StudyAccumulator,summary,METRICS
        rows=[]
        acc=StudyAccumulator()
        for seed in (1,2):
            records=[]
            for dose in (0.,1.):
                for policy in ("mean","guarded"):
                    metrics={m:float(seed+dose) for m in METRICS}
                    records.append({"seed":seed,"task":"t","policy":policy,"mechanism":"combined","dose":dose,"metrics":metrics})
            rows.extend(records)
            acc.add_world(seed,records)
        self.assertEqual(acc.summarize(),summary(rows))
        self.assertEqual(acc.analyze(100),effects(rows,100))

    def test_config_rejection(self):
        for c in ({"doses":[.1]}, {"seeds":[1,1]}, {"products":1}, {"unknown":True}):
            with self.assertRaises(ValueError):
                validated(c)

    def test_network_opt_in(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                run({"mechanisms":["combined"],"policies":["llm"],"model":"test"},temp)

    def test_end_to_end_and_integrity(self):
        config={"seeds":[1,2],"categories":1,"products":4,"tasks":1,
                "mechanisms":["combined","platform"],"doses":[0,1],
                "policies":["mean","guarded"],"bootstrap":100}
        with tempfile.TemporaryDirectory() as temp:
            a=Path(temp)/"a"
            b=Path(temp)/"b"
            self.assertEqual(run(config,a),16)
            self.assertTrue(verify(a))
            self.assertTrue(report(a).exists())
            self.assertTrue(all(replay(a,b).values()))
            for name in ("records.jsonl","summary.csv","effects.json"):
                self.assertEqual((a/name).read_bytes(),(b/name).read_bytes())
            with self.assertRaises(FileExistsError):
                run(config,a)
            (a/"summary.csv").write_text("changed")
            self.assertFalse(verify(a))

    def test_market(self):
        a=simulate(42,4)
        self.assertEqual(a,simulate(42,4))
        for row in a["rounds"]:
            self.assertAlmostEqual(sum(row["exposure"]),1)
            self.assertGreaterEqual(row["regret"],-1e-12)

if __name__=="__main__":
    unittest.main()
