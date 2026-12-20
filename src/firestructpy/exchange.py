"""FS-01 JSON adapter: input-only fields; no expected response read."""
from .model import Node, ElasticSection, FrameMember, Restraint, NodalLoad, Model


def from_fixture(case):
    s=case['section']; sec=ElasticSection(s['E_Pa'],s['A_m2'],s['I_m4'])
    nodes=tuple(Node(*p) for p in case['nodes_m'])
    if len(case['load_N_Nm']) != len(nodes):
        raise ValueError('load row count mismatch')
    return Model(nodes,tuple(FrameMember(i,j,sec) for i,j in case['elements']),
                 tuple(Restraint(*r) for r in case['fixed_dof']),
                 tuple(NodalLoad(i,*p) for i,p in enumerate(case['load_N_Nm'])))
