"""Hover text for the Setup inputs: what each value does in the model.

Checked against the model code and against runs that change one value at a
time (bundled presets). "Raising it" describes the usual direction with those
presets; another process can respond differently. Update a text when the model
changes.
"""

UNUSED = ("Not used by the model: changing it does not change any result.")


def _ic50(name: str) -> str:
    return (f"The {name} concentration at which growth is half as fast. It is "
            "used by the exponential and hyperbolic models only; the linear and "
            "power-decay models use the IC100 instead.")


def _phi(name: str) -> str:
    return (f"Shape of power-decay inhibition by {name}: growth factor = "
            "(1 - C / IC100)^φ. Below 1 the factor drops steeply near zero "
            "concentration and flattens; above 1 it stays high and falls late. "
            "It is used by the power-decay model only.")


HELP = {
    "excess_kinetics.Y_Glc": "Cells grown per mmol glucose when glucose is scarce, counting all its uses. What biomass synthesis does not take goes to energy, half of it to lactate. A higher yield leaves less for energy, so relatively more glutamine is burned when both are in excess.",
    "excess_kinetics.m_Glc": "Glucose a cell burns for upkeep, added to the catabolic glucose uptake. It also raises the highest lactate formation.",
    "excess_kinetics.C_Glc_limit": "Glucose concentration below which there is no excess uptake and no excess lactate from glucose.",
    "excess_kinetics.C_Gln_limit": "Glutamine concentration below which there is no excess uptake. Without it, no glutamine is burned.",
    "excess_kinetics.delta_q_Glc_Glc_max": "Most excess glucose a cell takes up when glucose is plentiful. It also sets how high the lactate formation can rise.",
    "excess_kinetics.K_Glc_Glc": "Glucose above the threshold at which half of the excess glucose uptake is reached. The excess lactate follows the same value.",
    "excess_kinetics.delta_q_Gln_Glc_max": "Most that plentiful glutamine adds to the glucose uptake; negative values reduce it. Lactate does not follow it, so a higher value lowers the lactate yield.",
    "excess_kinetics.K_Gln_Glc": "Glutamine above the threshold at which half of its effect on glucose uptake is reached.",
    "excess_kinetics.delta_q_Gln_Gln_max": "Most excess glutamine a cell takes up when glutamine is plentiful. It is burned, so it raises ammonia formation.",
    "excess_kinetics.K_Gln_Gln": "Glutamine above the threshold at which half of the excess glutamine uptake is reached.",
    "excess_kinetics.delta_q_Glc_Gln_max": "Most that plentiful glucose changes the glutamine uptake; negative values reduce it. The literature sets give 0.",
    "excess_kinetics.K_Glc_Gln": "Glucose above the threshold at which half of its effect on glutamine uptake is reached. It has no effect while the change itself is 0.",
    # Cells: growth
    "stoichiometry.Y_Lac_Glc": 'Lactate made per glucose in energy metabolism only. Higher values give less energy per glucose, so more glucose and lactate but less oxygen use.',
    "stoichiometry.Y_Gln_Glc": 'Glutamine burned per glucose in energy metabolism only. Higher values use more glutamine and oxygen and release more ammonia.',
    "stoichiometry.Y_X_Glc": 'Grams of dry cells grown per gram of glucose, measured over all uses. The part not needed for biomass goes to energy.',
    "stoichiometry.Y_X_Gln": 'Grams of dry cells grown per gram of glutamine, measured over all uses. It sets how much glutamine is burned per glucose.',
    "stoichiometry.td_measured": 'Doubling time at which the two biomass yields are taken to hold. It strongly affects the inferred lactate yield and does not change the maximum growth rate. For the GFI preset, 18 h is an assumption: its yields are averages over several studies.',
    "cell_properties.td": "Shortest doubling time, at unlimited nutrients and no inhibition; it sets the maximum growth rate, ln(2) / doubling time. A longer doubling time gives slower growth, longer batches and a lower space-time yield.",
    "initial_conditions.X_inoc": "Viable cell concentration at the start. A larger inoculum reaches the end of the batch sooner and usually raises the space-time yield. Later batches start from carried-over cells.",
    "kinetics.t_lag": "Growth is reduced during this time after the start and reaches its normal rate at the end of it. A longer lag phase delays the whole batch.",
    "kinetics.K_Glc": "Glucose concentration at which growth is half as fast (Monod). A higher value means glucose starts to limit growth earlier.",
    "kinetics.K_Gln": "Glutamine concentration at which growth is half as fast (Monod). A higher value means glutamine starts to limit growth earlier.",
    "kinetics.K_O2": "Dissolved oxygen concentration at which growth is half as fast (Monod). It has little effect while oxygen stays near its setpoint, and matters when oxygen supply falls short.",
    # Cells: inhibition
    "kinetics.IC50_Lac": _ic50("lactate"),
    "kinetics.IC100_Lac": "Lactate concentration at which growth stops; reaching it ends the run, with any inhibition model except 'No inhibition'. A higher value means weaker inhibition. The toxicity-based perfusion strategies also scale their response with it.",
    "kinetics.phi_power_decay_Lac": _phi("lactate"),
    "kinetics.IC50_Amm": _ic50("ammonia"),
    "kinetics.IC100_Amm": "Ammonia concentration at which growth stops; reaching it ends the run, with any inhibition model except 'No inhibition'. A higher value means weaker inhibition. The toxicity-based perfusion strategies also scale their response with it.",
    "kinetics.phi_power_decay_Amm": _phi("ammonia"),
    "kinetics.IC100_CO2": "Dissolved CO2 concentration at which growth stops. A higher value means weaker inhibition. CO2 builds up when gas flow is too low to strip it.",
    "kinetics.n_CO2": "Shape of CO2 inhibition: growth factor = 1 - (CO2 / IC100)^n. Below IC100, a higher exponent means weaker inhibition.",
    "kinetics.IC50_O2": "Dissolved oxygen level (above the threshold below) at which high oxygen halves growth. A higher value means weaker inhibition. It only matters when oxygen rises well above the usual setpoint.",
    "kinetics.n_O2": "Steepness of the inhibition by high oxygen. It only matters when oxygen rises well above the usual setpoint, and its effect is small.",
    "kinetics.C_O2_inh_min": "Dissolved oxygen below which oxygen inhibition is switched off. Only the amount above it inhibits, so a higher threshold means weaker inhibition at every oxygen level.",
    "kinetics.IC50_Osm": "Distance from the reference osmolality at which growth is half as fast, given as an absolute osmolality. It is used by the exponential and hyperbolic models only.",
    "kinetics.IC100_Osm": "Osmolality at which growth stops, in either direction from the reference. A higher value means less sensitive cells. It is used by the linear and power-decay models only.",
    "kinetics.phi_power_decay_Osm": _phi("osmolality"),
    "kinetics.Osm_baseline_inhibition": "Osmolality the cells are adapted to. Growth is best here, and every osmolality model measures the distance from it, in either direction.",
    # Cells: size and composition
    "cell_properties.max_cell_volume_fraction": "Largest share of the culture volume that cells may fill before the run stops. 0.25 matches the GFI preset's supplied limit.",
    "cell_properties.cell_diameter": 'Diameter of one cell. Sets how much of the culture volume the cells fill, and the highest cell concentration when that is derived from size. Not used for cell mass, which size predicts poorly.',
    "cell_properties.cell_density": 'Density of a cell. Only used to show the mass that size and density imply, as a check against the wet cell mass. It changes no result.',
    "cell_properties.wet_cell_mass": "Wet mass of one cell, in pg. Heavier cells need more substrate and oxygen each, so the final cell number falls, while biomass in kg can rise. It also converts cells/L to g/L.",
    "cell_properties.dry_mass_fraction": "Dry share of the wet cell mass. A higher value means more dry matter to build per cell, so more substrate use per cell and fewer cells, but more dry biomass per cell.",
    "cell_properties.protein_fraction": "Share of protein in dry mass. More protein means more amino-acid and less glucose use per cell when synthesis is from composition. Also sets the 'Protein use' indicator. Acts on the reactions only when biomass synthesis is set to 'From composition'; the four shares are divided by their sum.",
    "cell_properties.lipid_fraction": "Share of lipid in dry mass. Lipid is reduced, so more of it needs more glucose per gram of cells. Acts on the reactions only when biomass synthesis is set to 'From composition'; the four shares are divided by their sum.",
    "cell_properties.carbohydrate_fraction": "Share of carbohydrate in dry mass. It is made from glucose. Acts on the reactions only when biomass synthesis is set to 'From composition'; the four shares are divided by their sum.",
    "cell_properties.nucleic_acid_fraction": "Share of RNA and DNA in dry mass. More of it uses more glutamine and releases more glutamate. Acts on the reactions only when biomass synthesis is set to 'From composition'; the four shares are divided by their sum.",
    "cell_properties.Xv_min": "The run stops if cells fall below this, for example by washout, and no new batch is inoculated from fewer than 1.5 times this. It has no effect on a healthy culture.",
    "cell_properties.X_viscosity_limit": "The run stops when cells reach this concentration (broth too viscous). It only matters in processes that get this dense, such as perfusion.",
    # Vessel
    "reactor.V_reactor": "Total vessel volume. The culture volumes and feed flows scale with it. Gas transfer and liquid height change too, so the process is not simply scaled up.",
    "reactor.D_reactor": "Inner diameter. With the volume it sets the liquid height, pressure and gas velocity (and so kLa). In a shake flask it is the flask diameter.",
    "reactor.d_impeller": "Impeller diameter. Power input rises with its fifth power, so it strongly changes kLa at a given stirrer speed.",
    "reactor.power_number": "Drag of the impeller type (about 5 for a Rushton turbine). A higher value gives more power and kLa at the same stirrer speed.",
    "reactor.max_fill_fraction": "Maximum culture volume as a share of the vessel. Feeding stops or perfusion begins when the culture reaches this volume.",
    "reactor.batch_init_fraction": "Starting volume as a share of the maximum culture volume. A larger start leaves less room for feed.",
    "reactor.shaking_diameter": "Diameter of the shaker orbit. It changes kLa in the shake flask only.",
    "reactor.riser_area_fraction": "Share of the airlift cross-section that receives the gas. It changes liquid circulation, gas hold-up and kLa.",
    "reactor.loop_loss_coefficient": "Friction of the airlift loop. A higher value slows circulation, which keeps bubbles in the riser longer.",
    # Gas transfer
    "reactor.P_operating": "Headspace pressure. Higher pressure dissolves more oxygen, so less gas or stirring is needed, but it also holds back CO2.",
    "reactor.closure_transfer_coefficient": "How easily gas passes the flask closure. It limits oxygen entry and CO2 escape.",
    "reactor.medium_osmolality": "Used only in the shake flask kLa correlation. It does not set the culture osmolality; for that, see the medium osmolality values.",
    "reactor.bubble_diameter": "Bubble size. Smaller bubbles give more surface area and a higher kLa, so less gas is needed.",
    "gas_transfer.k_L_O2": "Liquid-side mass transfer coefficient. kLa is proportional to it. This is an assumed value: fit it to your own kLa measurements.",
    "gas_transfer.bubble_rise_velocity": "Speed of rising bubbles. Faster bubbles leave sooner, giving lower gas hold-up and kLa.",
    # Gas supply and control
    "reactor.N_min": "Lowest stirring or rocking rate (the held value if the cascade does not vary it). It sets the least mixing and gas transfer, which also affects CO2 removal and so pH.",
    "reactor.N_max": "Highest stirring or rocking rate, or the shaking frequency of a flask. It caps kLa: too low and oxygen can run out at high cell numbers. Extra headroom is not used.",
    "reactor.angle_min": "Lowest rocking angle. It sets the least gas transfer in the bag.",
    "reactor.angle_max": "Highest rocking angle. The control only uses it when the rocking rate alone cannot meet the oxygen demand.",
    "reactor.Fg_min": "Lowest gas flow (L gas per L culture per hour), or the held or headspace flow. More gas strips more CO2, which changes pH control and base use.",
    "reactor.Fg_max": "Highest gas flow. It caps oxygen transfer and CO2 removal. It has no effect if the control never needs that much.",
    "reactor.y_O2_min": "Oxygen share of the inlet gas before enrichment (0.21 is air), or the held value.",
    "reactor.y_O2_max": "Highest oxygen share of the inlet gas. It only matters when the control needs enrichment; too low a value then lets oxygen run out.",
    "reactor.y_CO2_min": "Lowest CO2 share of the inlet gas. CO2 is used to lower pH; in a shake flask this is the incubator CO2, which together with the total carbonate of the medium decides the pH.",
    "reactor.y_CO2_max": "Highest CO2 share the pH control may use to lower pH.",
    "reactor.DO_setpoint": "Dissolved oxygen the control tries to hold. A higher setpoint needs more gas or stirring and, with these presets, slightly slows growth through oxygen inhibition.",
    "reactor.pH_setpoint": "pH the control aims for. Note: the starting pH stays at 7.2, so a setpoint 0.2 or more away from 7.2 (with tolerance 0.2) stops the run at once. Within that range it did not change results in tests.",
    "reactor.pH_tolerance": "The run stops if pH leaves setpoint plus or minus this. It does not change the control, so it only matters when pH cannot be held.",
    "acid_base_properties.D_base_max": "Highest rate of base addition (volumes of base per culture volume per hour). Too low and pH cannot be held. In a shake flask it is zero.",
    "acid_base_properties.D_acid_max": "Highest rate of acid addition. It only matters when pH rises and CO2 cannot correct it. In a shake flask it is zero.",
    # Medium
    "initial_conditions.C_Glc_init": "Glucose at the start. Too little limits growth and ends the batch early; extra glucose adds little and raises osmolality.",
    "initial_conditions.C_Gln_init": "Glutamine at the start. It limits growth when it runs low; with these presets its effect is small.",
    "initial_conditions.C_AA_init": "Other amino acids at the start. With the presets the batch phase ends when they run out, so more gives more cells but also more lactate and ammonia.",
    "initial_conditions.C_Lac_init": "Lactate already in the medium. It adds to inhibition.",
    "initial_conditions.C_Amm_init": "Ammonia already in the medium. It adds to inhibition.",
    "initial_conditions.C_CT_init": "Total dissolved carbonate (CO2, bicarbonate, carbonate) at the start. It sets the buffer and CO2 level, and so pH control and CO2 inhibition.",
    "initial_conditions.osm_bg_init": "Osmolality of the salts not tracked separately. Growth is best near the reference osmolality, so both lower and higher values slow it.",
    # Schedule
    "process_schedule.max_culture_age": "Longest time one culture line runs before a fresh start. It limits long processes and how many batches follow each other.",
    "process_schedule.yearly_uptime": "Operating days per year. It scales yearly totals such as harvested biomass, not the space-time yield or a single batch.",
    # Feed: medium
    "fed_batch.C_Glc_feed": "Glucose in the feed. It sets how much glucose each litre of feed brings.",
    "fed_batch.C_Gln_feed": "Glutamine in the feed.",
    "fed_batch.C_AA_feed": "Other amino acids in the feed. Too little and they run out during feeding.",
    "fed_batch.osm_bg_feed": "Osmolality of the feed salts. Away from the reference osmolality, in either direction, it gradually slows growth.",
    "chemostat.C_Glc_feed": "Glucose in the chemostat medium. Lower values can limit the steady-state cell concentration.",
    "chemostat.C_Gln_feed": "Glutamine in the chemostat medium. With these presets it strongly affects the steady-state cell concentration.",
    "chemostat.C_AA_feed": "Other amino acids in the chemostat medium.",
    "chemostat.osm_bg_feed": "Osmolality of the chemostat medium salts. Away from the reference osmolality, in either direction, it slows growth.",
    # Feed: operation
    "fed_batch.F_L0_specific": "Feed flow at the start of feeding, per litre of starting volume. More feed dilutes the culture and fills the reactor sooner.",
    "fed_batch.r": "Exponential increase of the feed: flow = start flow x exp(r x time). A higher value fills the reactor sooner.",
    "fed_batch.feed_slope": "Amount the feed flow increases each hour (linear strategy).",
    "fed_batch.CSFR": "Feed per cell per hour: flow = CSFR x cell concentration x volume.",
    "fed_batch.C_Glc_setpoint": "Glucose level the feed tries to hold. The result is very sensitive to it, so check the glucose and volume profiles.",
    "fed_batch.C_Glc_setpoint_Kp": "Strength of the correction towards the glucose setpoint. Zero means feeding only replaces consumption. In tests the preset value gave a much lower yield than zero.",
    "fed_batch.C_Glc_setpoint_deadband": "Errors in glucose smaller than this are not corrected.",
    "fed_batch.C_Glc_batch_trigger": "Feeding starts when glucose falls to this level. It has no effect if the batch phase ends for another reason first, such as amino acids running out.",
    "reactor.F_L_max_specific": "Ceiling on feed or perfusion flow (per culture volume per hour). It only matters when a strategy asks for more.",
    "chemostat.Xv_chemostat_trig": "Cell concentration that switches to chemostat during feeding. It has no effect if the culture is already above it when feeding starts, or never reaches it; then the switch happens when the reactor is full.",
    "chemostat.D": "Culture volumes replaced per hour. Too high washes cells out; a higher rate also uses more medium.",
    # Perfusion: medium
    "perfusion.C_Glc_feed": "Glucose in the perfusion medium. Under the glucose setpoint strategy a richer medium means less flow is needed.",
    "perfusion.C_Gln_feed": "Glutamine in the perfusion medium. Too little slows growth.",
    "perfusion.C_AA_feed": "Other amino acids in the perfusion medium.",
    "perfusion.osm_bg_feed": "Osmolality of the perfusion medium salts. It affects growth through osmolality.",
    # Perfusion: operation
    "perfusion.D_baseline": "Perfusion rate in culture volumes per hour (the base rate for step and proportional strategies). Faster exchange removes waste sooner but uses more medium.",
    "perfusion.D_1_multiplier": "Rate after lactate or ammonia reaches 25 % of its IC100, as a multiple of the baseline.",
    "perfusion.D_2_multiplier": "Rate after lactate or ammonia reaches 50 % of its IC100. It has no effect if neither gets that high.",
    "perfusion.k_Lac": "Extra perfusion rate per unit of lactate (relative to its IC100).",
    "perfusion.k_Amm": "Extra perfusion rate per unit of ammonia (relative to its IC100).",
    "perfusion.C_Glc_setpoint": "Glucose level perfusion tries to hold. The result is very sensitive to it: in tests a higher setpoint used more medium and gave far fewer cells.",
    "perfusion.C_Glc_setpoint_Kp": "Strength of the correction towards the glucose setpoint. Its effect was very small in tests.",
    "perfusion.C_Glc_setpoint_deadband": "Errors in glucose smaller than this are not corrected.",
    "perfusion.C_Lac_pf_trig": "Lactate level that switches from fed-batch to perfusion.",
    "perfusion.C_Amm_pf_trig": "Ammonia level that switches from fed-batch to perfusion.",
    "perfusion.Xv_pf_trig": "Cell concentration that switches from fed-batch to perfusion.",
    "perfusion.Xv_harvest_stop": "Concentrated fed-batch is harvested when cells reach this. A higher value means a longer run and more biomass.",
    "perfusion.min_perfusion_runtime_h": "The harvest stop is ignored until perfusion has run this long. It only matters if the harvest concentration is reached sooner.",
    "perfusion.B": "Bleed rate: share of culture, with cells, removed per hour. More bleed gives fewer cells in the reactor and more cell harvest flow.",
    "perfusion.eff_separator": "Share of cells the separator keeps. Lower values lose cells with the spent medium and can wash the culture out.",
    "perfusion.CSPR": "Medium per cell per hour: perfusion rate = CSPR x cell concentration. A higher value uses more medium for the same number of cells.",
}

CHOICES = {
    "excess_set": "Measured data for the excess model of overflow metabolism. The optimised set is an invented cell line with less lactate and ammonia. The values are in mmol per cell of those cultures.",
    "excess_at": "Only for the reactions and curves on this page. It does not change the simulation.",
    "anabolism": "Supplied uses the preset's growth reaction. From composition derives it, the biomass formula and its molar mass from the four fractions.",
    "catabolism": "Supplied uses the preset's energy reaction. Fixed and measured yields balance it from two yields, given directly or inferred from biomass yields. Excess kinetics models overflow metabolism: it changes the two yields with the glucose and glutamine concentrations during a run.",
    "growth_preset": 'Sets the starting doubling time, cell size and density, and the lowest and highest cell concentration.',
    "stoich_preset": 'Sets the starting composition, biomass formula, cell mass and the anabolic and catabolic reactions.',
    "viscosity_limit_source": 'Supplied uses the value in cells/L. Cell diameter divides the highest cell volume fraction by the volume of one cell, so larger cells stop at a lower concentration.',
    "reactor": "Changes the gas transfer correlation, the allowed controls and the starting vessel values.",
    "mode": "Decides the phases of the process: whether medium is fed, exchanged or removed.",
    "duration": "One batch shows a single run. The full culture age repeats batches and projects totals to a year.",
    "bag": "Sets the starting values and the kLa correlation, which was measured in a bag of this size.",
    "inhibition_switch": "Whether this compound inhibits growth. 'No inhibition' sets its growth factor to 1. It does not change the nutrient limitation or any other part of the model.",
    "inhibition_model": "How growth falls with this inhibitor, or 'No inhibition'. Each model uses its own constants, which are the inputs shown under it. Linear and power decay reach zero growth at the IC100; exponential and hyperbolic approach zero without reaching it, so only the IC100 stop condition ends such a run.",
    "cascade": "The order in which the settings are raised to hold dissolved oxygen.",
    "gas_model": "Well-mixed: gas has one composition. Plug flow: oxygen in the bubbles falls with height. Unlimited: the gas flow never limits transfer.",
    "feed": "How the feed flow is calculated over time.",
    "perfusion": "How the perfusion rate is calculated over time.",
}
