"""Constraint curriculum: learn all maneuvers, clean the grasp, then refine gait."""
from command_curriculum import CurriculumTraining


# Keep all maneuver families visible in every stage. The order is straight, mild arc,
# slow stop, strong arc, medium stop, reversal, full stop, turn-stop, pivot-stop.
FULL_MIX = (.12, .04, .04, .05, .05, .15, .15, .20, .20)


class ThreeStageTraining(CurriculumTraining):
    """Three stages numbered 1..3, matching todo.txt.

    Stage 1: all maneuvers, relaxed gait, shallow hand/tray penetration recorded.
    Stage 2: same maneuvers/gait, progressively tighten hand/tray penetration.
    Stage 3: strict 1 mm contact rule and progressively restore natural gait.
    """
    stage = 1

    def __init__(self, args):
        super().__init__(args)
        full = self.root_states.new_tensor(FULL_MIX)
        self.mixtures = [full, full, full, full]
        self.full_gait_weight = float(args.gait_weight)
        self.stage_started = 0
        self.stage_progress = 0.
        self.configure_stage(self.stage, 0.)

    def configure_stage(self, stage, progress=0.):
        if stage not in (1, 2, 3):
            raise ValueError(f'Invalid three-stage curriculum stage: {stage}')
        progress = max(0., min(1., float(progress)))
        self.stage = stage
        self.stage_progress = progress

        # Task tracking remains fully active. These scales only affect gait aesthetics.
        if stage < 3:
            gait = .15
            self.weight = .15*self.full_gait_weight
            self.contact_tolerance = .001       # diagnostic violation threshold
            self.severe_contact_tolerance = .005 if stage == 1 else .005-.004*progress
            self.contact_mode = 'record_only' if stage == 1 else 'penalty'
            self.contact_penalty = 0. if stage == 1 else 6.*progress
        else:
            gait = .15+.85*progress
            self.weight = gait*self.full_gait_weight
            self.contact_tolerance = .001
            self.severe_contact_tolerance = .001
            self.contact_mode = 'terminate'
            self.contact_penalty = 0.
        self.stride_gait_scale = gait
        self.alternation_scale = gait

    def release_radius(self, ids):
        # Keep the release distribution fixed so the curriculum changes one main axis:
        # constraint strictness. A separate experiment can study ball-offset curricula.
        return self.ball_radius[ids].fill_(.014)
