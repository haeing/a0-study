// reaction_a0_study.C
// ROOT6 macro for:
//   (1) pi+ p -> a0+ p, a0+ -> eta pi+, eta -> pi+ pi- pi0
//   (2) pi+ p -> a0+ p, a0+ -> K+ K0bar, K0bar -> KS0 -> pi+ pi-
//   (3) pi+ p -> eta pi+ p (non-resonant), eta -> pi+ pi- pi0
//
// Run:
//   root -l -q 'reaction_a0_study.C+(500000,12345,1.8,4000)'
//
// Main output:
//   reaction_a0_study.root
//   reaction_a0_study_summary.pdf
//
// Units: GeV, cm, ns, degrees.
//
// Notes:
// - Initial proton is at rest; the pion beam momentum is an input parameter.
// - Channel-dependent Flatte PDFs are tabulated once and sampled with TH1::GetRandom().
// - Production and decay angular distributions are isotropic (phase-space model).
// - The forward-proton kinematic acceptance is included; detector resolution, energy loss,
//   reconstruction efficiency, and final-state interactions are not included.
// - eta and a0 vertex displacements are physically generated but are effectively zero
//   on detector scales. KS0 gives a measurable displaced vertex.

#include <TFile.h>
#include <TTree.h>
#include <TH1D.h>
#include <TH2D.h>
#include <THStack.h>
#include <TCanvas.h>
#include <TLegend.h>
#include <TLorentzVector.h>
#include <TVector3.h>
#include <TRandom3.h>
#include <TGenPhaseSpace.h>
#include <TMath.h>
#include <TStyle.h>
#include <TLine.h>
#include <TParameter.h>
#include <TString.h>
#include <TStopwatch.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <vector>

namespace A0Study {

// ---------- masses [GeV] ----------
constexpr double M_PI_CH = 0.13957039;
constexpr double M_PI0   = 0.1349768;
constexpr double M_PROTON= 0.938272088;
constexpr double M_ETA   = 0.547862;
constexpr double M_K_CH  = 0.493677;
constexpr double M_K0    = 0.497611;

// ---------- nominal a0(980) model parameters ----------
constexpr double M_A0    = 0.980;
constexpr double G_ETA_PI = 0.324; // effective Flatte coupling [GeV]
constexpr double G_KK     = 0.329; // effective Flatte coupling [GeV]

// ---------- proper decay lengths [cm] ----------
// eta: Gamma ~1.31 keV -> c*tau ~1.506e-8 cm
constexpr double CTAU_ETA_CM = 1.506e-8;
// KS0 PDG mean proper decay length
constexpr double CTAU_KS_CM  = 2.6844;
// a0 is broad and prompt. Approximate c*tau from 75 MeV width.
constexpr double CTAU_A0_CM  = 2.63e-13;

// ---------- branching fractions / cross sections ----------
constexpr double BR_ETA_PIP_PIM_PI0 = 0.2292;
constexpr double BR_KS_PIP_PIM       = 0.6920;
constexpr double PROB_K0BAR_TO_KS    = 0.5;

// PDG-style ratio Gamma(a0 -> KK)/Gamma(a0 -> eta pi).
// Since a0(980) is a threshold state, this is model-dependent.
constexpr double R_KK_OVER_ETAPI = 0.183;

// User input: sigma(pi+p -> a0+p -> eta pi+ p) = 0.3 mb = 300 ub.
// Non-resonant eta pi p is three times the resonant eta-pi yield.
constexpr double SIGMA_A0_ETAPI_UB = 300.0;
constexpr double SIGMA_NR_ETAPI_UB = 3.0 * SIGMA_A0_ETAPI_UB;
// If 0.3 mb is the eta-pi decay-channel cross section, then:
constexpr double SIGMA_A0_KK_UB = SIGMA_A0_ETAPI_UB * R_KK_OVER_ETAPI;

enum Channel { kA0EtaPi=0, kA0KK=1, kNonResEtaPi=2 };

struct EventRecord {
  Int_t channel = -1;
  Double_t weight_ub = 0.0;

  Double_t p_forward_p = 0.0;
  Double_t theta_forward_p_deg = 0.0;
  Double_t cos_forward_p = 0.0;

  Double_t m_eta_pi = -1.0;
  Double_t m_kk = -1.0;
  Double_t m_all_primary = -1.0;
  Double_t missing_mass_p = -1.0;
  Bool_t proton_accepted = false;
  Double_t observable_vertex_distance_cm = -1.0;

  Double_t a0_decay_length_cm = -1.0;
  Double_t eta_decay_length_cm = -1.0;
  Double_t ks_decay_length_cm = -1.0;

  Double_t eta_beta_gamma = -1.0;
  Double_t ks_beta_gamma = -1.0;

  Double_t p_eta = -1.0;
  Double_t theta_eta_deg = -1.0;
  Double_t p_ks = -1.0;
  Double_t theta_ks_deg = -1.0;
};

double LambdaKallen(double x, double y, double z) {
  const double v = x*x + y*y + z*z - 2.0*x*y - 2.0*x*z - 2.0*y*z;
  return (v > 0.0) ? std::sqrt(v) : 0.0;
}

double TwoBodyPCM(double M, double m1, double m2) {
  if (M <= m1 + m2) return 0.0;
  return LambdaKallen(M*M, m1*m1, m2*m2)/(2.0*M);
}

std::complex<double> ComplexRho(double m, double m1, double m2) {
  if (m <= 0.0) return {0.0,0.0};
  const double a = 1.0 - std::pow((m1+m2)/m,2);
  const double b = 1.0 - std::pow((m1-m2)/m,2);
  return std::sqrt(std::complex<double>(a*b,0.0));
}

double OpenChannelRho(double m, double m1, double m2) {
  if (m <= m1+m2) return 0.0;
  return std::real(ComplexRho(m,m1,m2));
}

std::complex<double> A0FlatteAmplitude(double m) {
  const std::complex<double> rhoEtaPi = ComplexRho(m,M_ETA,M_PI_CH);

  // Isospin-averaged K Kbar phase-space factor.
  const std::complex<double> rhoKpKm = ComplexRho(m,M_K_CH,M_K_CH);
  const std::complex<double> rhoKpK0 = ComplexRho(m,M_K_CH,M_K0);
  const std::complex<double> rhoKK = 0.5*(rhoKpKm + rhoKpK0);

  const std::complex<double> widthTerm =
      G_ETA_PI*rhoEtaPi + G_KK*rhoKK;

  const std::complex<double> denominator =
      std::complex<double>(M_A0*M_A0 - m*m,0.0)
      - std::complex<double>(0.0,1.0)*widthTerm;

  return 1.0/denominator;
}

double ProductionPCM(double m, double sqrtS) {
  return TwoBodyPCM(sqrtS,m,M_PROTON);
}

// Differential line shape for a specific observed a0 decay channel.
// The production phase-space factor is included because the beam momentum is fixed.
double A0ChannelDensity(double m, int channel, double sqrtS) {
  if (m <= M_ETA + M_PI_CH || m >= sqrtS-M_PROTON) return 0.0;

  const double prod = ProductionPCM(m,sqrtS);
  if (prod <= 0.0) return 0.0;

  const double amp2 = std::norm(A0FlatteAmplitude(m));

  double decayPS = 0.0;
  if (channel == kA0EtaPi) {
    decayPS = OpenChannelRho(m,M_ETA,M_PI_CH);
  } else if (channel == kA0KK) {
    // The generated final state is K+ K0bar.
    decayPS = OpenChannelRho(m,M_K_CH,M_K0);
  } else {
    return 0.0;
  }

  // Common factors cancel in acceptance studies. This shape is proportional to
  // two-body production phase space x |Flatte|^2 x decay-channel phase space.
  return prod * amp2 * decayPS;
}

TH1D* BuildFlattePDF(const char* name,
                       const char* title,
                       int channel,
                       double sqrtS,
                       int nBins=4000) {
  const double lo = (channel == kA0KK)
                  ? (M_K_CH + M_K0)
                  : (M_ETA + M_PI_CH);
  const double hi = sqrtS - M_PROTON;
  if (hi <= lo) return nullptr;

  TH1D* h = new TH1D(name,title,nBins,lo,hi);
  h->SetDirectory(nullptr);
  h->Sumw2(false);

  double integral = 0.0;
  for (int ib=1; ib<=h->GetNbinsX(); ++ib) {
    const double m = h->GetBinCenter(ib);
    const double y = A0ChannelDensity(m,channel,sqrtS);
    h->SetBinContent(ib,std::max(0.0,y));
    integral += std::max(0.0,y) * h->GetBinWidth(ib);
  }

  if (!(integral > 0.0)) {
    delete h;
    return nullptr;
  }

  // Unit-area PDF. TH1::GetRandom samples according to the bin contents.
  h->Scale(1.0/integral);
  return h;
}

double SampleA0Mass(TH1D* pdf, TRandom3& rng) {
  if (!pdf || pdf->Integral() <= 0.0) return -1.0;
  return pdf->GetRandom(&rng);
}

TLorentzVector TwoBodyDecay(const TLorentzVector& parent,
                            double m1, double m2,
                            TRandom3& rng,
                            TLorentzVector& d2) {
  const double p = TwoBodyPCM(parent.M(),m1,m2);
  const double c = rng.Uniform(-1.0,1.0);
  const double s = std::sqrt(std::max(0.0,1.0-c*c));
  const double phi = rng.Uniform(0.0,2.0*TMath::Pi());

  TVector3 v(p*s*std::cos(phi), p*s*std::sin(phi), p*c);
  TLorentzVector d1(v, std::sqrt(p*p+m1*m1));
  d2.SetPxPyPzE(-v.X(),-v.Y(),-v.Z(),std::sqrt(p*p+m2*m2));

  const TVector3 boost = parent.BoostVector();
  d1.Boost(boost);
  d2.Boost(boost);
  return d1;
}

double DecayLengthCm(const TLorentzVector& p4, double ctauCm, TRandom3& rng) {
  if (p4.M() <= 0.0 || ctauCm <= 0.0) return 0.0;
  const double betaGamma = p4.P()/p4.M();
  return rng.Exp(betaGamma*ctauCm);
}


bool GenerateUnweighted(TGenPhaseSpace& gen, TRandom3& rng) {
  const double wmax = gen.GetWtMax();
  if (!(wmax > 0.0)) return false;
  for (int it=0; it<100000; ++it) {
    const double w = gen.Generate();
    if (rng.Uniform(0.0,wmax) <= w) return true;
  }
  return false;
}

double ThetaDeg(const TLorentzVector& p4) {
  return p4.Theta()*TMath::RadToDeg();
}

void FillForwardProton(EventRecord& r, const TLorentzVector& p) {
  r.p_forward_p = p.P();
  r.theta_forward_p_deg = ThetaDeg(p);
  r.cos_forward_p = p.CosTheta();
}

} // namespace A0Study

void reaction_a0_study(Long64_t nEventsPerChannel=1000000,
                          UInt_t seed=12345,
                          double pBeam=1.8,
                          int nFlatteBins=4000) {
  using namespace A0Study;

  TStopwatch timer;
  timer.Start();

  gStyle->SetOptStat(0);
  gStyle->SetTitleSize(0.045,"XYZ");
  gStyle->SetLabelSize(0.040,"XYZ");

  if (nEventsPerChannel <= 0) {
    std::cerr << "nEventsPerChannel must be positive.\n";
    return;
  }
  if (pBeam <= 0.0) {
    std::cerr << "pBeam must be positive.\n";
    return;
  }
  if (nFlatteBins < 100) nFlatteBins = 100;

  TRandom3 rng(seed);

  TLorentzVector beam(0,0,pBeam,std::sqrt(pBeam*pBeam+M_PI_CH*M_PI_CH));
  TLorentzVector target(0,0,0,M_PROTON);
  TLorentzVector initial = beam + target;
  const double sqrtS = initial.M();

  std::cout << "sqrt(s) = " << sqrtS << " GeV\n";
  std::cout << "sigma(a0->eta pi) = " << SIGMA_A0_ETAPI_UB << " ub\n";
  std::cout << "sigma(a0->KK)     = " << SIGMA_A0_KK_UB << " ub\n";
  std::cout << "sigma(nonres eta pi p) = " << SIGMA_NR_ETAPI_UB << " ub\n";

  std::cout << "beam momentum = " << pBeam << " GeV/c\n";
  std::cout << "Flatte table bins = " << nFlatteBins << "\n";

  std::unique_ptr<TH1D> hFlatteEtaPi(
      BuildFlattePDF("h_flatte_pdf_etaPi",
                     "a_{0}^{+} Flatt#acute{e} PDF for #eta#pi^{+};M_{#eta#pi} [GeV/c^{2}];normalized density",
                     kA0EtaPi,sqrtS,nFlatteBins));
  std::unique_ptr<TH1D> hFlatteKK(
      BuildFlattePDF("h_flatte_pdf_KK",
                     "a_{0}^{+} Flatt#acute{e} PDF for K^{+}#bar{K}^{0};M_{K#bar{K}} [GeV/c^{2}];normalized density",
                     kA0KK,sqrtS,nFlatteBins));

  if (!hFlatteEtaPi || !hFlatteKK) {
    std::cerr << "Failed to build one or more Flatte sampling tables.\n";
    return;
  }

  const double visibleSigma[3] = {
    SIGMA_A0_ETAPI_UB * BR_ETA_PIP_PIM_PI0,
    SIGMA_A0_KK_UB * PROB_K0BAR_TO_KS * BR_KS_PIP_PIM,
    SIGMA_NR_ETAPI_UB * BR_ETA_PIP_PIM_PI0
  };

  const char* chName[3] = {"a0_etaPi","a0_KK","nonres_etaPi"};
  const char* chTitle[3] = {"a_{0}^{+}#rightarrow#eta#pi^{+}",
                            "a_{0}^{+}#rightarrowK^{+}#bar{K}^{0}",
                            "non-resonant #eta#pi^{+}p"};

  auto fout = std::make_unique<TFile>("reaction_a0_study.root","RECREATE");

  TTree tree("events","Generated reaction study events");
  EventRecord r;
  tree.Branch("channel",&r.channel,"channel/I");
  tree.Branch("weight_ub",&r.weight_ub,"weight_ub/D");
  tree.Branch("p_forward_p",&r.p_forward_p,"p_forward_p/D");
  tree.Branch("theta_forward_p_deg",&r.theta_forward_p_deg,"theta_forward_p_deg/D");
  tree.Branch("cos_forward_p",&r.cos_forward_p,"cos_forward_p/D");
  tree.Branch("m_eta_pi",&r.m_eta_pi,"m_eta_pi/D");
  tree.Branch("m_kk",&r.m_kk,"m_kk/D");
  tree.Branch("m_all_primary",&r.m_all_primary,"m_all_primary/D");
  tree.Branch("missing_mass_p",&r.missing_mass_p,"missing_mass_p/D");
  tree.Branch("proton_accepted",&r.proton_accepted,"proton_accepted/O");
  tree.Branch("observable_vertex_distance_cm",&r.observable_vertex_distance_cm,
              "observable_vertex_distance_cm/D");
  tree.Branch("a0_decay_length_cm",&r.a0_decay_length_cm,"a0_decay_length_cm/D");
  tree.Branch("eta_decay_length_cm",&r.eta_decay_length_cm,"eta_decay_length_cm/D");
  tree.Branch("ks_decay_length_cm",&r.ks_decay_length_cm,"ks_decay_length_cm/D");
  tree.Branch("eta_beta_gamma",&r.eta_beta_gamma,"eta_beta_gamma/D");
  tree.Branch("ks_beta_gamma",&r.ks_beta_gamma,"ks_beta_gamma/D");
  tree.Branch("p_eta",&r.p_eta,"p_eta/D");
  tree.Branch("theta_eta_deg",&r.theta_eta_deg,"theta_eta_deg/D");
  tree.Branch("p_ks",&r.p_ks,"p_ks/D");
  tree.Branch("theta_ks_deg",&r.theta_ks_deg,"theta_ks_deg/D");

  TH1D* hPp[3];
  TH1D* hThetaP[3];
  TH2D* hPThetaP[3];
  TH1D* hMissingMassP[3];
  TH1D* hMissingMassPAcc[3];
  TH1D* hMEtaPi[3];
  TH1D* hMEtaPiAcc[3];
  TH1D* hMKK[3];
  TH1D* hMKKAcc[3];
  TH1D* hMAll[3];
  TH1D* hDecayEta[3];
  TH1D* hDecayKS[3];
  TH1D* hDecayAllLog[3];
  TH1D* hObservableVertex[3];
  TH1D* hObservableVertexAcc[3];
  TH2D* hDalitz[3];
  TH2D* hMMvsMass[3];
  TH1D* hPairMassAll[3];
  TH1D* hPairMassAccepted[3];
  TH1D* hProtonPAll[3];
  TH1D* hProtonPAccepted[3];
  TH1D* hProtonThetaAll[3];
  TH1D* hProtonThetaAccepted[3];
  TH1D* hAccVsPairMass[3];
  TH1D* hAccVsProtonP[3];
  TH1D* hAccVsProtonTheta[3];

  for (int c=0;c<3;++c) {
    hPp[c] = new TH1D(Form("h_p_proton_%s",chName[c]),
                      Form("%s;forward proton momentum [GeV/c];weighted yield [#mub/bin]",chTitle[c]),
                      240,0,1.8);
    hThetaP[c] = new TH1D(Form("h_theta_proton_%s",chName[c]),
                          Form("%s;forward proton angle [deg];weighted yield [#mub/bin]",chTitle[c]),
                          180,0,180);
    hPThetaP[c] = new TH2D(Form("h2_p_theta_proton_%s",chName[c]),
                           Form("%s;proton angle [deg];proton momentum [GeV/c]",chTitle[c]),
                           180,0,180,180,0,1.8);
    hMissingMassP[c] = new TH1D(Form("h_missing_mass_p_%s",chName[c]),
                                Form("%s;MM(p) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                                300,0.6,1.4);
    hMissingMassPAcc[c] = new TH1D(Form("h_missing_mass_p_acc_%s",chName[c]),
                                   Form("%s, accepted proton;MM(p) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                                   300,0.6,1.4);
    hMEtaPi[c] = new TH1D(Form("h_m_eta_pi_%s",chName[c]),
                          Form("%s;M(#eta#pi^{+}) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                          300,0.65,1.35);
    hMEtaPiAcc[c] = new TH1D(Form("h_m_eta_pi_acc_%s",chName[c]),
                             Form("%s, accepted proton;M(#eta#pi^{+}) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                             300,0.65,1.35);
    hMKK[c] = new TH1D(Form("h_m_kk_%s",chName[c]),
                       Form("%s;M(K^{+}#bar{K}^{0}) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                       240,0.97,1.21);
    hMKKAcc[c] = new TH1D(Form("h_m_kk_acc_%s",chName[c]),
                          Form("%s, accepted proton;M(K^{+}#bar{K}^{0}) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                          240,0.97,1.21);
    hMAll[c] = new TH1D(Form("h_m_all_primary_%s",chName[c]),
                        Form("%s;M(primary mesons + p) [GeV/c^{2}];weighted yield [#mub/bin]",chTitle[c]),
                        200,sqrtS-0.01,sqrtS+0.01);
    hDecayEta[c] = new TH1D(Form("h_eta_decay_length_%s",chName[c]),
                            Form("%s;#eta flight length [cm];weighted yield [#mub/bin]",chTitle[c]),
                            200,0,2e-7);
    hDecayKS[c] = new TH1D(Form("h_ks_decay_length_%s",chName[c]),
                           Form("%s;K_{S}^{0} flight length [cm];weighted yield [#mub/bin]",chTitle[c]),
                           300,0,60);
    hDecayAllLog[c] = new TH1D(Form("h_log10_decay_length_%s",chName[c]),
                               Form("%s;log_{10}(flight length / cm);weighted yield [#mub/bin]",chTitle[c]),
                               300,-15,3);
    hObservableVertex[c] = new TH1D(Form("h_observable_vertex_distance_%s",chName[c]),
                                    Form("%s;reaction-to-decay vertex distance [cm];weighted yield [#mub/bin]",chTitle[c]),
                                    300,0,10);
    hObservableVertexAcc[c] = new TH1D(Form("h_observable_vertex_distance_acc_%s",chName[c]),
                                       Form("%s, accepted proton;reaction-to-decay vertex distance [cm];weighted yield [#mub/bin]",chTitle[c]),
                                       300,0,10);
    hDalitz[c] = new TH2D(Form("h2_dalitz_%s",chName[c]),
                          Form("%s;M^{2}(meson pair) [GeV^{2}/c^{4}];M^{2}(p + first meson) [GeV^{2}/c^{4}]",chTitle[c]),
                          220,0.4,1.8,220,1.8,4.0);
    hMMvsMass[c] = new TH2D(Form("h2_mm_vs_pairmass_%s",chName[c]),
                            Form("%s;MM(p) [GeV/c^{2}];generated meson-pair mass [GeV/c^{2}]",chTitle[c]),
                            240,0.6,1.4,240,0.6,1.4);

    hPairMassAll[c] = new TH1D(Form("h_pairmass_all_%s",chName[c]),
                                  Form("%s;meson-pair mass [GeV/c^{2}];events",chTitle[c]),
                                  160,0.65,1.17);
    hPairMassAccepted[c] = new TH1D(Form("h_pairmass_accepted_%s",chName[c]),
                                   Form("%s;meson-pair mass [GeV/c^{2}];accepted events",chTitle[c]),
                                   160,0.65,1.17);
    hProtonPAll[c] = new TH1D(Form("h_proton_p_all_counts_%s",chName[c]),
                              Form("%s;proton momentum [GeV/c];events",chTitle[c]),
                              180,0,1.8);
    hProtonPAccepted[c] = new TH1D(Form("h_proton_p_accepted_counts_%s",chName[c]),
                                   Form("%s;proton momentum [GeV/c];accepted events",chTitle[c]),
                                   180,0,1.8);
    hProtonThetaAll[c] = new TH1D(Form("h_proton_theta_all_counts_%s",chName[c]),
                                  Form("%s;proton angle [deg];events",chTitle[c]),
                                  180,0,180);
    hProtonThetaAccepted[c] = new TH1D(Form("h_proton_theta_accepted_counts_%s",chName[c]),
                                       Form("%s;proton angle [deg];accepted events",chTitle[c]),
                                       180,0,180);

    hAccVsPairMass[c] = new TH1D(Form("h_acceptance_vs_pairmass_%s",chName[c]),
                                 Form("%s;meson-pair mass [GeV/c^{2}];proton acceptance",chTitle[c]),
                                 160,0.65,1.17);
    hAccVsProtonP[c] = new TH1D(Form("h_acceptance_vs_proton_p_%s",chName[c]),
                                Form("%s;proton momentum [GeV/c];proton acceptance",chTitle[c]),
                                180,0,1.8);
    hAccVsProtonTheta[c] = new TH1D(Form("h_acceptance_vs_proton_theta_%s",chName[c]),
                                    Form("%s;proton angle [deg];proton acceptance",chTitle[c]),
                                    180,0,180);

    hPp[c]->Sumw2(); hThetaP[c]->Sumw2(); hPThetaP[c]->Sumw2();
    hMissingMassP[c]->Sumw2(); hMissingMassPAcc[c]->Sumw2();
    hMEtaPi[c]->Sumw2(); hMEtaPiAcc[c]->Sumw2();
    hMKK[c]->Sumw2(); hMKKAcc[c]->Sumw2();
    hMAll[c]->Sumw2(); hDecayEta[c]->Sumw2(); hDecayKS[c]->Sumw2();
    hDecayAllLog[c]->Sumw2(); hObservableVertex[c]->Sumw2();
    hObservableVertexAcc[c]->Sumw2(); hDalitz[c]->Sumw2(); hMMvsMass[c]->Sumw2();
  }

  // Event weights make each generated sample integrate to its visible cross section.
  const double eventWeight[3] = {
    visibleSigma[0]/double(nEventsPerChannel),
    visibleSigma[1]/double(nEventsPerChannel),
    visibleSigma[2]/double(nEventsPerChannel)
  };

  Long64_t nGenerated[3] = {0,0,0};
  Long64_t nProtonAccepted[3] = {0,0,0};

  for (int channel=0; channel<3; ++channel) {
    Long64_t accepted=0;
    Long64_t trials=0;

    while (accepted < nEventsPerChannel) {
      ++trials;
      r = EventRecord{};
      r.channel = channel;
      r.weight_ub = eventWeight[channel];

      TLorentzVector proton, eta, bachelorPi, a0;
      TLorentzVector kPlus, k0bar, kS;
      TLorentzVector piEtaPlus, piEtaMinus, piEta0;
      TLorentzVector piKsPlus, piKsMinus;

      if (channel == kA0EtaPi || channel == kA0KK) {
        TH1D* massPdf = (channel == kA0EtaPi) ? hFlatteEtaPi.get() : hFlatteKK.get();
        const double ma0 = SampleA0Mass(massPdf,rng);
        if (ma0 < 0.0) continue;


        a0 = TwoBodyDecay(initial,ma0,M_PROTON,rng,proton);
        r.a0_decay_length_cm = DecayLengthCm(a0,CTAU_A0_CM,rng);

        if (channel == kA0EtaPi) {
          eta = TwoBodyDecay(a0,M_ETA,M_PI_CH,rng,bachelorPi);
          r.m_eta_pi = (eta+bachelorPi).M();
          r.m_all_primary = (eta+bachelorPi+proton).M();

          // eta -> pi+ pi- pi0 phase-space decay
          TGenPhaseSpace etaDecay;
          double etaMasses[3] = {M_PI_CH,M_PI_CH,M_PI0};
          if (!etaDecay.SetDecay(eta,3,etaMasses)) continue;
          if (!GenerateUnweighted(etaDecay,rng)) continue;
          piEtaPlus  = *etaDecay.GetDecay(0);
          piEtaMinus = *etaDecay.GetDecay(1);
          piEta0     = *etaDecay.GetDecay(2);

          r.eta_decay_length_cm = DecayLengthCm(eta,CTAU_ETA_CM,rng);
          r.observable_vertex_distance_cm =
              r.a0_decay_length_cm + r.eta_decay_length_cm;
          r.eta_beta_gamma = eta.P()/eta.M();
          r.p_eta = eta.P();
          r.theta_eta_deg = ThetaDeg(eta);

          hDecayEta[channel]->Fill(r.eta_decay_length_cm,r.weight_ub);
          if (r.eta_decay_length_cm>0)
            hDecayAllLog[channel]->Fill(std::log10(r.eta_decay_length_cm),r.weight_ub);

          hDalitz[channel]->Fill((eta+bachelorPi).M2(),(proton+eta).M2(),r.weight_ub);
        } else {
          kPlus = TwoBodyDecay(a0,M_K_CH,M_K0,rng,k0bar);
          kS = k0bar; // K0bar component projected onto KS; four-momentum unchanged.
          r.m_kk = (kPlus+k0bar).M();
          r.m_all_primary = (kPlus+k0bar+proton).M();

          piKsPlus = TwoBodyDecay(kS,M_PI_CH,M_PI_CH,rng,piKsMinus);
          r.ks_decay_length_cm = DecayLengthCm(kS,CTAU_KS_CM,rng);
          r.observable_vertex_distance_cm =
              r.a0_decay_length_cm + r.ks_decay_length_cm;
          r.ks_beta_gamma = kS.P()/kS.M();
          r.p_ks = kS.P();
          r.theta_ks_deg = ThetaDeg(kS);

          hDecayKS[channel]->Fill(r.ks_decay_length_cm,r.weight_ub);
          if (r.ks_decay_length_cm>0)
            hDecayAllLog[channel]->Fill(std::log10(r.ks_decay_length_cm),r.weight_ub);

          hDalitz[channel]->Fill((kPlus+k0bar).M2(),(proton+kPlus).M2(),r.weight_ub);
        }
      } else {
        // Direct non-resonant 3-body phase space: pi+ p -> eta pi+ p
        TGenPhaseSpace prod;
        double masses[3] = {M_ETA,M_PI_CH,M_PROTON};
        if (!prod.SetDecay(initial,3,masses)) continue;
        if (!GenerateUnweighted(prod,rng)) continue;

        eta       = *prod.GetDecay(0);
        bachelorPi= *prod.GetDecay(1);
        proton    = *prod.GetDecay(2);

        TGenPhaseSpace etaDecay;
        double etaMasses[3] = {M_PI_CH,M_PI_CH,M_PI0};
        if (!etaDecay.SetDecay(eta,3,etaMasses)) continue;
        if (!GenerateUnweighted(etaDecay,rng)) continue;
        piEtaPlus  = *etaDecay.GetDecay(0);
        piEtaMinus = *etaDecay.GetDecay(1);
        piEta0     = *etaDecay.GetDecay(2);

        r.m_eta_pi = (eta+bachelorPi).M();
        r.m_all_primary = (eta+bachelorPi+proton).M();
        r.eta_decay_length_cm = DecayLengthCm(eta,CTAU_ETA_CM,rng);
        r.observable_vertex_distance_cm = r.eta_decay_length_cm;
        r.eta_beta_gamma = eta.P()/eta.M();
        r.p_eta = eta.P();
        r.theta_eta_deg = ThetaDeg(eta);

        hDecayEta[channel]->Fill(r.eta_decay_length_cm,r.weight_ub);
        if (r.eta_decay_length_cm>0)
          hDecayAllLog[channel]->Fill(std::log10(r.eta_decay_length_cm),r.weight_ub);

        hDalitz[channel]->Fill((eta+bachelorPi).M2(),(proton+eta).M2(),r.weight_ub);
      }

      FillForwardProton(r,proton);
      r.missing_mass_p = (initial-proton).M();
      r.proton_accepted =
          (r.p_forward_p > 1.15) &&
          (r.theta_forward_p_deg > 2.0) &&
          (r.theta_forward_p_deg < 7.0);

      ++nGenerated[channel];
      if (r.proton_accepted) ++nProtonAccepted[channel];

      hPp[channel]->Fill(r.p_forward_p,r.weight_ub);
      hThetaP[channel]->Fill(r.theta_forward_p_deg,r.weight_ub);
      hPThetaP[channel]->Fill(r.theta_forward_p_deg,r.p_forward_p,r.weight_ub);
      hMissingMassP[channel]->Fill(r.missing_mass_p,r.weight_ub);
      if (r.m_eta_pi>0) hMEtaPi[channel]->Fill(r.m_eta_pi,r.weight_ub);
      if (r.m_kk>0) hMKK[channel]->Fill(r.m_kk,r.weight_ub);
      hMAll[channel]->Fill(r.m_all_primary,r.weight_ub);
      if (r.observable_vertex_distance_cm>=0.0)
        hObservableVertex[channel]->Fill(r.observable_vertex_distance_cm,r.weight_ub);

      const double pairMass = (r.m_eta_pi>0.0) ? r.m_eta_pi : r.m_kk;
      if (pairMass>0.0) {
        hMMvsMass[channel]->Fill(r.missing_mass_p,pairMass,r.weight_ub);
        hPairMassAll[channel]->Fill(pairMass);
      }
      hProtonPAll[channel]->Fill(r.p_forward_p);
      hProtonThetaAll[channel]->Fill(r.theta_forward_p_deg);

      if (r.proton_accepted) {
        if (pairMass>0.0) hPairMassAccepted[channel]->Fill(pairMass);
        hProtonPAccepted[channel]->Fill(r.p_forward_p);
        hProtonThetaAccepted[channel]->Fill(r.theta_forward_p_deg);
        hMissingMassPAcc[channel]->Fill(r.missing_mass_p,r.weight_ub);
        if (r.m_eta_pi>0) hMEtaPiAcc[channel]->Fill(r.m_eta_pi,r.weight_ub);
        if (r.m_kk>0) hMKKAcc[channel]->Fill(r.m_kk,r.weight_ub);
        if (r.observable_vertex_distance_cm>=0.0)
          hObservableVertexAcc[channel]->Fill(r.observable_vertex_distance_cm,r.weight_ub);
      }

      tree.Fill();
      ++accepted;
    }

    std::cout << "Generated " << accepted << " events for " << chName[channel]
              << " using " << trials << " trials; visible sigma = "
              << visibleSigma[channel] << " ub\n";
  }

  // Metadata
  TParameter<double>("beam_momentum_GeVc",pBeam).Write();
  TParameter<double>("sqrt_s_GeV",sqrtS).Write();
  TParameter<double>("beam_momentum_GeV_c",pBeam).Write();
  TParameter<int>("flatte_table_bins",nFlatteBins).Write();
  hFlatteEtaPi->Write("h_flatte_pdf_etaPi");
  hFlatteKK->Write("h_flatte_pdf_KK");
  TParameter<double>("sigma_a0_etapi_ub",SIGMA_A0_ETAPI_UB).Write();
  TParameter<double>("sigma_a0_kk_ub",SIGMA_A0_KK_UB).Write();
  TParameter<double>("sigma_nonres_etapi_ub",SIGMA_NR_ETAPI_UB).Write();
  TParameter<double>("BR_eta_pippimpi0",BR_ETA_PIP_PIM_PI0).Write();
  TParameter<double>("BR_KS_pippi",BR_KS_PIP_PIM).Write();
  TParameter<double>("K0bar_to_KS_probability",PROB_K0BAR_TO_KS).Write();
  TParameter<double>("R_KK_over_etapi",R_KK_OVER_ETAPI).Write();

  tree.Write();

  // Build bin-by-bin acceptance histograms using binomial uncertainties.
  for (int c=0;c<3;++c) {
    hAccVsPairMass[c]->Divide(hPairMassAccepted[c],hPairMassAll[c],1.0,1.0,"B");
    hAccVsProtonP[c]->Divide(hProtonPAccepted[c],hProtonPAll[c],1.0,1.0,"B");
    hAccVsProtonTheta[c]->Divide(hProtonThetaAccepted[c],hProtonThetaAll[c],1.0,1.0,"B");
    hAccVsPairMass[c]->SetMinimum(0.0); hAccVsPairMass[c]->SetMaximum(1.05);
    hAccVsProtonP[c]->SetMinimum(0.0); hAccVsProtonP[c]->SetMaximum(1.05);
    hAccVsProtonTheta[c]->SetMinimum(0.0); hAccVsProtonTheta[c]->SetMaximum(1.05);
  }

  // ---------- plotting ----------
  const int colors[3] = {kRed+1,kBlue+1,kGreen+2};
  for (int c=0;c<3;++c) {
    for (TH1* h : {static_cast<TH1*>(hPp[c]),static_cast<TH1*>(hThetaP[c]),
                   static_cast<TH1*>(hMissingMassP[c]),static_cast<TH1*>(hMissingMassPAcc[c]),
                   static_cast<TH1*>(hMEtaPi[c]),static_cast<TH1*>(hMEtaPiAcc[c]),
                   static_cast<TH1*>(hMKK[c]),static_cast<TH1*>(hMKKAcc[c]),
                   static_cast<TH1*>(hMAll[c]),static_cast<TH1*>(hDecayEta[c]),
                   static_cast<TH1*>(hDecayKS[c]),static_cast<TH1*>(hDecayAllLog[c]),
                   static_cast<TH1*>(hObservableVertex[c]),
                   static_cast<TH1*>(hObservableVertexAcc[c])}) {
      h->SetLineColor(colors[c]);
      h->SetLineWidth(2);
    }
  }

  TCanvas c1("c_summary","summary",1200,900);
  c1.Print("reaction_a0_study_summary.pdf[");

  auto drawOverlay = [&](TH1D* h0, TH1D* h1, TH1D* h2,
                         const char* totalName,
                         const char* totalTitle) {
    TH1D* hs[3] = {h0,h1,h2};
    TH1D* hTotal = static_cast<TH1D*>(h0->Clone(totalName));
    hTotal->SetTitle(totalTitle);
    hTotal->Add(h1);
    hTotal->Add(h2);
    hTotal->SetLineColor(kBlack);
    hTotal->SetLineWidth(3);

    double ymax = hTotal->GetMaximum();
    for (int c=0;c<3;++c) ymax = std::max(ymax,hs[c]->GetMaximum());

    bool first=true;
    for (int c=0;c<3;++c) {
      if (hs[c]->Integral()<=0.0) continue;
      hs[c]->SetMaximum(1.20*ymax);
      hs[c]->Draw(first ? "hist" : "hist same");
      first=false;
    }
    hTotal->SetMaximum(1.20*ymax);
    hTotal->Draw(first ? "hist" : "hist same");

    auto leg = new TLegend(0.53,0.64,0.89,0.89);
    leg->SetBorderSize(0);
    leg->AddEntry(h0,chTitle[0],"l");
    leg->AddEntry(h1,chTitle[1],"l");
    leg->AddEntry(h2,chTitle[2],"l");
    leg->AddEntry(hTotal,"total","l");
    leg->Draw();
    hTotal->Write();
  };

  c1.Clear();
  drawOverlay(hPp[0],hPp[1],hPp[2],"h_p_proton_total",
              "All reactions;forward proton momentum [GeV/c];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hThetaP[0],hThetaP[1],hThetaP[2],"h_theta_proton_total",
              "All reactions;forward proton angle [deg];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hMissingMassP[0],hMissingMassP[1],hMissingMassP[2],
              "h_missing_mass_p_total",
              "All reactions: missing mass from measured proton;MM(p) [GeV/c^{2}];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hMissingMassPAcc[0],hMissingMassPAcc[1],hMissingMassPAcc[2],
              "h_missing_mass_p_acc_total",
              "Accepted proton: p>1.15 GeV/c, 2^{#circ}<#theta<7^{#circ};MM(p) [GeV/c^{2}];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hMEtaPi[0],hMEtaPi[1],hMEtaPi[2],"h_m_eta_pi_total",
              "Generated #eta#pi mass;M(#eta#pi^{+}) [GeV/c^{2}];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hMEtaPiAcc[0],hMEtaPiAcc[1],hMEtaPiAcc[2],"h_m_eta_pi_acc_total",
              "Accepted-proton #eta#pi mass;M(#eta#pi^{+}) [GeV/c^{2}];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hMKK[0],hMKK[1],hMKK[2],"h_m_kk_total",
              "Generated K#bar{K} mass;M(K^{+}#bar{K}^{0}) [GeV/c^{2}];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hMKKAcc[0],hMKKAcc[1],hMKKAcc[2],"h_m_kk_acc_total",
              "Accepted-proton K#bar{K} mass;M(K^{+}#bar{K}^{0}) [GeV/c^{2}];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hObservableVertex[0],hObservableVertex[1],hObservableVertex[2],
              "h_observable_vertex_distance_total",
              "Reaction-to-observable-decay vertex distance;distance [cm];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  drawOverlay(hObservableVertexAcc[0],hObservableVertexAcc[1],hObservableVertexAcc[2],
              "h_observable_vertex_distance_acc_total",
              "Accepted proton: reaction-to-observable-decay vertex distance;distance [cm];weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");

  c1.Clear();
  c1.SetLogy();
  drawOverlay(hDecayAllLog[0],hDecayAllLog[1],hDecayAllLog[2],
              "h_log10_decay_length_total",
              "Decay-length scale comparison;log_{10}(flight length / cm);weighted yield [#mub/bin]");
  c1.Print("reaction_a0_study_summary.pdf");
  c1.SetLogy(0);

  for (int c=0;c<3;++c) {
    c1.Clear();
    hPThetaP[c]->Draw("colz");
    TLine pCut(2.0,1.15,7.0,1.15);
    pCut.SetLineColor(kRed+1); pCut.SetLineWidth(3); pCut.Draw();
    TLine thLow(2.0,1.15,2.0,1.8);
    TLine thHigh(7.0,1.15,7.0,1.8);
    thLow.SetLineColor(kRed+1); thHigh.SetLineColor(kRed+1);
    thLow.SetLineWidth(3); thHigh.SetLineWidth(3);
    thLow.Draw(); thHigh.Draw();
    c1.Print("reaction_a0_study_summary.pdf");

    c1.Clear(); hDalitz[c]->Draw("colz");
    c1.Print("reaction_a0_study_summary.pdf");

    c1.Clear(); hMMvsMass[c]->Draw("colz");
    c1.Print("reaction_a0_study_summary.pdf");
  }

  for (int c=0;c<3;++c) {
    c1.Clear(); hAccVsPairMass[c]->Draw("E1");
    c1.Print("reaction_a0_study_summary.pdf");
    c1.Clear(); hAccVsProtonP[c]->Draw("E1");
    c1.Print("reaction_a0_study_summary.pdf");
    c1.Clear(); hAccVsProtonTheta[c]->Draw("E1");
    c1.Print("reaction_a0_study_summary.pdf");
  }

  c1.Print("reaction_a0_study_summary.pdf]");

  std::cout << "\n============================================================\n";
  std::cout << "Proton detector cut: p > 1.15 GeV/c and 2 < theta < 7 deg\n";
  std::cout << "------------------------------------------------------------\n";
  std::cout << "Channel                 Generated   Accepted   Acceptance"
            << "   visible sigma   sigma after cut\n";
  for (int c=0;c<3;++c) {
    const double acc = (nGenerated[c]>0)
                     ? double(nProtonAccepted[c])/double(nGenerated[c]) : 0.0;
    std::cout << Form("%-22s %9lld %10lld %10.4f %% %12.6f ub %12.6f ub\n",
                     chName[c],
                     static_cast<Long64_t>(nGenerated[c]),
                     static_cast<Long64_t>(nProtonAccepted[c]),
                     100.0*acc, visibleSigma[c], visibleSigma[c]*acc);
    TParameter<double>(Form("proton_acceptance_%s",chName[c]),acc).Write();
    TParameter<double>(Form("sigma_after_proton_cut_%s_ub",chName[c]),
                       visibleSigma[c]*acc).Write();
  }
  std::cout << "============================================================\n\n";

  fout->Write();
  fout->Close();

  timer.Stop();
  std::cout << "Runtime: " << timer.RealTime() << " s real, "
            << timer.CpuTime() << " s CPU\n";

  std::cout << "\nVisible cross sections after requested decay BRs:\n"
            << "  a0 -> eta pi, eta -> pi+pi-pi0 : " << visibleSigma[0] << " ub\n"
            << "  a0 -> K+K0bar, K0bar->KS->pi+pi-: " << visibleSigma[1] << " ub\n"
            << "  nonres eta pi p, eta charged mode: " << visibleSigma[2] << " ub\n"
            << "\nOutput: reaction_a0_study.root and reaction_a0_study_summary.pdf\n";
}
