"""Check clock ambiguity, contradictory meridiems and exact-hour boundaries before validation."""
from normalize import project


def render(choices,text):
    return project(dict(candidates=choices,turns=[dict(role="user",turn=1,text=text)]))["turns"][0]["text"]


if __name__=="__main__":
    pairs=[
        (["08:30","20:30"],"I meant 8:30.","I meant 8:30."),
        (["08:30","20:30"],"I meant 8:30 am.","I meant 08:30."),
        (["08:30","20:30"],"I meant 8:30 p.m.","I meant 20:30."),
        (["20:30","21:30"],"Only 8:30 am works.","Only 8:30 am works."),
        (["00:00","12:00"],"12:00 p.m. or 12:00 am","12:00 or 00:00"),
        (["16:30","17:30"],"5:30 PM, then 4:30.","17:30, then 16:30."),
        (["2","4"],"Two passengers, not four.","2 passengers, not 4."),
    ]
    for choices,text,expected in pairs:
        assert render(choices,text)==expected
        assert render(choices[::-1],text)==expected
    print("Verified",2*len(pairs),"renderings")
