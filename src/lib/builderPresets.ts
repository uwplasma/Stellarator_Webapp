import type { QiOmnMethod } from "./nearAxisQi";

export interface PresetSpec {
  slug: string;
  label: string;
  id: number | null;
  nfp: number;
  rc: number[];
  zs: number[];
  rc1: number;
  rc2: number;
  rc3: number;
  zs1: number;
  zs2: number;
  zs3: number;
  etabar: number;
  B0: number;
  I2: number;
  B2c: number;
  B2s: number;
  p2: number;
  sigma0: number;
  openingRadius: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
  r_singularity: number;
  L_grad_grad_B: number;
  B20_variation: number;
  beta: number;
  DMerc_times_r2: number;
}

export interface QiPresetSpec {
  slug: string;
  label: string;
  nfp: number;
  rc: number[];
  zs: number[];
  B0_1: number;
  d_over_curvature: number;
  d_svals: number[];
  omn_method: QiOmnMethod;
  k_buffer: number;
  p_buffer: number;
  delta?: number;
  radius: number;
}

export const QS_BUILDER_PRESETS: PresetSpec[] = [
  {
    slug: "precise-qa",
    label: "Precise QA (nfp=2)",
    id: null,
    nfp: 2,
    rc: [
      1.0038581971135636, 0.18400998741139907, 0.021723381370503204, 0.0025968236014410812,
      0.00030601568477064874, 3.5540509760304384e-5, 4.102693907398271e-6, 5.154300428457222e-7,
      4.8802742243232844e-8, 7.3011320375259876e-9,
    ],
    zs: [
      0.0, -0.1581148860568176, -0.02060702320552523, -0.002558840496952667,
      -0.0003061368667524159, -3.600111450532304e-5, -4.174376962124085e-6, -4.557462755956434e-7,
      -8.173481495049928e-8, -3.732477282851326e-9,
    ],
    rc1: 0.18400998741139907,
    rc2: 0.021723381370503204,
    rc3: 0.0025968236014410812,
    zs1: -0.1581148860568176,
    zs2: -0.02060702320552523,
    zs3: -0.002558840496952667,
    etabar: -0.6783912804454629,
    B0: 1.006541121335688,
    I2: 0.0,
    B2c: 0.26859318908803137,
    B2s: 0.0,
    p2: 0.0,
    sigma0: 0.0,
    openingRadius: 0.06,
    axis_length: 6.67719857487092,
    min_R0: 0.839307456794549,
    iota: 0.42263175213622795,
    max_elongation: 4.682834739680217,
    min_L_grad_B: 0.6306914869080659,
    r_singularity: 0.4116390531556501,
    L_grad_grad_B: 0.5598455479664576,
    B20_variation: 0.014645074923593931,
    beta: 0.0,
    DMerc_times_r2: 0.0,
  },
  {
    slug: "precise-qh",
    label: "Precise QH (nfp=4)",
    id: null,
    nfp: 4,
    rc: [
      1.0033608429348413, 0.19993025252481125, 0.03142704185268144, 0.004672593645851904,
      0.0005589954792333977, 3.298415996551805e-5, -7.337736061708705e-6, -2.8829857667619663e-6,
      -4.51059545517434e-7,
    ],
    zs: [
      0.0, 0.1788824025525348, 0.028597666614604524, 0.004302393796260442,
      0.0005283708386982674, 3.5146899855826326e-5, -5.907671188908183e-6, -2.3945326611145963e-6,
      -6.87509350019021e-7,
    ],
    rc1: 0.19993025252481125,
    rc2: 0.03142704185268144,
    rc3: 0.004672593645851904,
    zs1: 0.1788824025525348,
    zs2: 0.028597666614604524,
    zs3: 0.004302393796260442,
    etabar: -1.5002839921360023,
    B0: 1.003244143729638,
    I2: 0.0,
    B2c: 0.37896407142157423,
    B2s: 0.0,
    p2: 0.0,
    sigma0: 0.0,
    openingRadius: 0.055,
    axis_length: 7.98456921249623,
    min_R0: 0.8307606789161514,
    iota: -1.2448763206980535,
    max_elongation: 3.6211941343648655,
    min_L_grad_B: 0.33878616110968185,
    r_singularity: 0.3471819635176593,
    L_grad_grad_B: 0.28562086014122684,
    B20_variation: 0.12162765122803254,
    beta: 0.0,
    DMerc_times_r2: 0.0,
  },
  {
    slug: "xgstels-149171",
    label: "2-Period QH (XGStels)",
    id: 149171,
    nfp: 2,
    rc: [1.0, -0.625766, -0.05896673, 0.009872502],
    zs: [0.0, -0.5113231, -0.04337693, -0.00015678958],
    rc1: -0.625766,
    rc2: -0.05896673,
    rc3: 0.009872502,
    zs1: -0.5113231,
    zs2: -0.04337693,
    zs3: -0.00015678958,
    etabar: -0.9619252,
    B0: 1.0,
    I2: 0.0,
    B2c: -2.559401,
    B2s: 0.0,
    p2: -164601.75,
    sigma0: 0.0,
    openingRadius: 0.015,
    axis_length: 9.960510893380729,
    min_R0: 0.3251397926360367,
    iota: -1.591320253493148,
    max_elongation: 4.121615789709928,
    min_L_grad_B: 0.2880419743883769,
    r_singularity: 0.1901995182347874,
    L_grad_grad_B: 0.1917945569736486,
    B20_variation: 3.2993203588129845,
    beta: 0.0074827827661995,
    DMerc_times_r2: 0.0990219798374636,
  },
  {
    slug: "xgstels-102598",
    label: "3-Period QH (XGStels)",
    id: 102598,
    nfp: 3,
    rc: [1.0, -0.6502829, -8.08686e-05, -0.0066359364],
    zs: [0.0, 0.69714487, 0.0066246637, 0.008999409],
    rc1: -0.6502829,
    rc2: -8.08686e-05,
    rc3: -0.0066359364,
    zs1: 0.69714487,
    zs2: 0.0066246637,
    zs3: 0.008999409,
    etabar: -1.073991,
    B0: 1.0,
    I2: 0.0,
    B2c: -0.31223068,
    B2s: 0.0,
    p2: -20361.812,
    sigma0: 0.0,
    openingRadius: 0.018,
    axis_length: 14.4108966483021,
    min_R0: 0.3430002755485474,
    iota: 2.2016737592554314,
    max_elongation: 4.225812838163005,
    min_L_grad_B: 0.523395559671166,
    r_singularity: 0.2490248670087377,
    L_grad_grad_B: 0.3355587281338257,
    B20_variation: 0.4411171737346815,
    beta: 0.0015867617817995,
    DMerc_times_r2: 0.0177111988049295,
  },
  {
    slug: "xgstels-61083",
    label: "4-Period QH (XGStels)",
    id: 61083,
    nfp: 4,
    rc: [1.0, -0.6554299, 0.05173871, 0.007905093],
    zs: [0.0, -0.6775354, 0.048601277, 0.009957209],
    rc1: -0.6554299,
    rc2: 0.05173871,
    rc3: 0.007905093,
    zs1: -0.6775354,
    zs2: 0.048601277,
    zs3: 0.009957209,
    etabar: -1.2233214,
    B0: 1.0,
    I2: 0.0,
    B2c: -0.017525554,
    B2s: 0.0,
    p2: -16714.875,
    sigma0: 0.0,
    openingRadius: 0.020,
    axis_length: 18.125580067333743,
    min_R0: 0.4042139025405047,
    iota: -2.88909994636907,
    max_elongation: 3.333983156743708,
    min_L_grad_B: 0.5853113697024543,
    r_singularity: 0.345750045480913,
    L_grad_grad_B: 0.400655435803441,
    B20_variation: 0.2313221055258492,
    beta: 0.0025120554491878,
    DMerc_times_r2: 0.0062340949633536,
  },
  {
    slug: "xgstels-112264",
    label: "5-Period QH (XGStels)",
    id: 112264,
    nfp: 5,
    rc: [1.0, 0.5004145, 0.018009815, -0.0021894362],
    zs: [0.0, -0.51292974, -0.01789916, 0.0014470604],
    rc1: 0.5004145,
    rc2: 0.018009815,
    rc3: -0.0021894362,
    zs1: -0.51292974,
    zs2: -0.01789916,
    zs3: 0.0014470604,
    etabar: -1.6550002,
    B0: 1.0,
    I2: 0.0,
    B2c: -0.65041685,
    B2s: 0.0,
    p2: -92464.91,
    sigma0: 0.0,
    openingRadius: 0.036,
    axis_length: 17.226548765012232,
    min_R0: 0.5197847608942538,
    iota: 3.485932071571564,
    max_elongation: 2.4141020413937566,
    min_L_grad_B: 0.4945426550313852,
    r_singularity: 0.2956139358885185,
    L_grad_grad_B: 0.3515789869736877,
    B20_variation: 0.5143918826811444,
    beta: 0.0101539870524068,
    DMerc_times_r2: 0.0256181310229097,
  },
];


export const QI_BUILDER_PRESETS: QiPresetSpec[] = [
  {
    slug: "qi-nfp1-plh-buffer",
    label: "QI nfp=1 (PLH buffer)",
    nfp: 1,
    rc: [1.0, 0.0, -0.2],
    zs: [0.0, 0.0, 0.35],
    B0_1: 0.1,
    d_over_curvature: 0.0,
    d_svals: [0.0, 1.08, 0.26, 0.46],
    omn_method: "buffer",
    k_buffer: 3,
    p_buffer: 4,
    radius: 0.04,
  },
  {
    slug: "qi-nfp2-smooth",
    label: "QI nfp=2",
    nfp: 2,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.14],
    B0_1: 0.14,
    d_over_curvature: 0.6,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.035,
  },
  {
    slug: "qi-nfp3-smooth",
    label: "QI nfp=3",
    nfp: 3,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.08],
    B0_1: 0.12,
    d_over_curvature: 0.65,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.03,
  },
  {
    slug: "qi-nfp4-smooth",
    label: "QI nfp=4",
    nfp: 4,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.05],
    B0_1: 0.11,
    d_over_curvature: 0.7,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.025,
  },
  {
    slug: "qi-nfp5-smooth",
    label: "QI nfp=5",
    nfp: 5,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.035],
    B0_1: 0.1,
    d_over_curvature: 0.72,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.016,
  },
];

