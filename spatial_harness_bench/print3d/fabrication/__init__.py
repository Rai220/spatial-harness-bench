"""Fabrication-tooling drawings, in the numbered order of the exercise."""

from . import (
    bayonet_contact,
    drill_guide,
    duct_pattern,
    folded_nest,
    follower_shoe,
    forming_block,
    keyed_comb,
    parting_insert,
    trim_guide,
    weld_saddle,
)

TOOLING = (
    duct_pattern.case,
    drill_guide.case,
    weld_saddle.case,
    parting_insert.case,
    forming_block.case,
    folded_nest.case,
    trim_guide.case,
    keyed_comb.case,
    follower_shoe.case,
    bayonet_contact.case,
)
