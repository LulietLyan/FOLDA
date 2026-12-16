import unittest
from folda.lifetime import Event, assign, lifetimes


class Lifetime(unittest.TestCase):
    def test_delayed_branch(self):
        graph=[Event(creates=("a",)), Event(reads=("a",),submit="x"),
               Event(reads=("a",)), Event(creates=("b",)),
               Event(wait="x"), Event(creates=("c",))]
        self.assertEqual(lifetimes(graph)["a"], (0,4))
        self.assertEqual(assign(graph), {"a":0,"b":1,"c":0})
        self.assertEqual(assign(graph,False)["c"],2)

    def test_old_and_new_cannot_alias(self):
        graph=[Event(creates=("x",)), Event(reads=("x",),creates=("y",))]
        self.assertNotEqual(*assign(graph).values())

    def test_bad_orders(self):
        root=Event(creates=("x",))
        for graph in ([root,root],[Event(wait="lost")],
                      [root, Event(reads=("x",),submit="r")],
                      [root,Event(reads=("x",),submit="r"),Event(updates=("x",)),Event(wait="r")],
                      [root,Event(updates=("x",),submit="r"),Event(reads=("x",)),Event(wait="r")]):
            with self.assertRaises(ValueError):
                assign(graph)
