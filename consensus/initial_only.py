"""Collect fresh triads with paired private records shown only in the opening prompt."""
from pathlib import Path

from .continuation import ROOT
from .triads import init


BASE=ROOT/"initial_only"
GROUPS=BASE/"groups"
HORIZON=21


def initialize(path=GROUPS):
    briefing=dict(paired=True,offset=.8,pilot=False,equal=False,timing="initial",rounds=HORIZON)
    init(Path(path),count=12,first=12101,briefings=[briefing]*12)


if __name__=="__main__":
    initialize()
