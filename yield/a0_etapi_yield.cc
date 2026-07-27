// Yield and reconstructed-mass study for
//   pi+ p -> a0+ p, a0+ -> eta pi+, eta -> pi+ pi- pi0.
//
// Run from the repository root, for example:
//   root -l -q 'yield/a0_etapi_yield.cc+(1000000,1.0,12345,1.8,0.002)'
//
// Arguments: number of MC events, beam days, random seed,
//            pion momentum [GeV/c], mass resolution sigma [GeV/c^2].

// Outputs are written in the current directory:
//   a0_etapi_yield.root
//   a0_etapi_yield_summary.pdf

// The beam and LH2 target constants come from ../basic-property.hh.  The
// signal line shape and proton acceptance are the same as in
// ../phase-space/reaction_a0_study.cc.

// Acceptance correction is bin-by-bin.  It corrects detector acceptance but
// does not unfold migration caused by the Gaussian mass resolution.

#include "../basic-property.hh"

#include <TCanvas.h>
#include <TFile.h>
#include <TH1D.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TLorentzVector.h>
#include <TMath.h>
#include <TParameter.h>
#include <TRandom3.h>
#include <TStyle.h>
#include <TVector3.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>

namespace A0EtaPiYield {

constexpr double kMPi = 0.13957039;
constexpr double kMP  = 0.938272088;
constexpr double kMEta = 0.547862;
constexpr double kMA0 = 0.980;
constexpr double kGEtaPi = 0.324;
constexpr double kGKK = 0.329;
constexpr double kMKCharged = 0.493677;
constexpr double kMK0 = 0.497611;
// 0.3 mb = 300 ub.
constexpr double kSigmaEtaPiUb = 300.0;
constexpr double kBrEtaTo3Pi = 0.2292;
constexpr double kUbToCm2 = 1.e-30;
constexpr double kProtonPMin = 1.15;
constexpr double kProtonThetaMin = 2.0;
constexpr double kProtonThetaMax = 7.0;

double TwoBodyMomentum(double M, double m1, double m2) {
  const double a = M*M-(m1+m2)*(m1+m2);
  const double b = M*M-(m1-m2)*(m1-m2);
  return (a > 0.0 && b > 0.0) ? std::sqrt(a*b)/(2.0*M) : 0.0;
}

std::complex<double> Rho(double m, double m1, double m2) {
  if (m <= 0.0) return {0.0,0.0};
  const double x = 1.0-std::pow((m1+m2)/m,2);
  const double y = 1.0-std::pow((m1-m2)/m,2);
  return std::sqrt(std::complex<double>(x*y,0.0));
}

double Density(double m, double sqrtS) {
  if (m <= kMEta+kMPi || m >= sqrtS-kMP) return 0.0;
  const double pProd = TwoBodyMomentum(sqrtS,m,kMP);
  const double rhoEtaPi = std::real(Rho(m,kMEta,kMPi));
  if (pProd <= 0.0 || rhoEtaPi <= 0.0) return 0.0;
  const std::complex<double> rhoKK =
      0.5*(Rho(m,kMKCharged,kMKCharged)+Rho(m,kMKCharged,kMK0));
  const std::complex<double> denom =
      std::complex<double>(kMA0*kMA0-m*m,0.0)
      -std::complex<double>(0.0,1.0)*(kGEtaPi*Rho(m,kMEta,kMPi)+kGKK*rhoKK);
  return pProd*rhoEtaPi/std::norm(denom);
}

std::unique_ptr<TH1D> MakeMassPdf(double sqrtS) {
  auto h = std::make_unique<TH1D>("h_mass_pdf",
      "Generated a_{0}^{+} line shape;M_{#eta#pi} [GeV/c^{2}];density",4000,
      kMEta+kMPi,sqrtS-kMP);
  h->SetDirectory(nullptr);
  for (int i=1;i<=h->GetNbinsX();++i)
    h->SetBinContent(i,Density(h->GetBinCenter(i),sqrtS));
  const double integral = h->Integral("width");
  if (integral > 0.0) h->Scale(1.0/integral);
  return h;
}

void TwoBodyProduction(const TLorentzVector& initial, double resonanceMass,
                       TRandom3& rng, TLorentzVector& a0,
                       TLorentzVector& proton) {
  const double p = TwoBodyMomentum(initial.M(),resonanceMass,kMP);
  const double c = rng.Uniform(-1.0,1.0);
  const double s = std::sqrt(std::max(0.0,1.0-c*c));
  const double phi = rng.Uniform(0.0,2.0*TMath::Pi());
  const TVector3 v(p*s*std::cos(phi),p*s*std::sin(phi),p*c);
  a0.SetVectM(v,resonanceMass);
  proton.SetVectM(-v,kMP);
  const TVector3 boost = initial.BoostVector();
  a0.Boost(boost);
  proton.Boost(boost);
}

double IntegralAndError(const TH1D& h, double& error) {
  return h.IntegralAndError(1,h.GetNbinsX(),error);
}

} // namespace A0EtaPiYield

void a0_etapi_yield(Long64_t nEvents=1000000,
                    double beamDays=1.0,
                    UInt_t seed=12345,
                    double pBeam=1.8,
                    double massResolution=0.002) {
  using namespace A0EtaPiYield;

  if (nEvents <= 0 || beamDays <= 0.0 || pBeam <= 0.0 || massResolution < 0.0) {
    std::cerr << "Require nEvents>0, beamDays>0, pBeam>0, resolution>=0.\n";
    return;
  }

  gStyle->SetOptStat(0);
  TH1::SetDefaultSumw2(true);
  TRandom3 rng(seed);

  const TLorentzVector beam(0,0,pBeam,std::sqrt(pBeam*pBeam+kMPi*kMPi));
  const TLorentzVector target(0,0,0,kMP);
  const TLorentzVector initial = beam+target;
  const double sqrtS = initial.M();
  auto massPdf = MakeMassPdf(sqrtS);

  // basic-property.hh: particles/spill, spill length, beam-profile fraction,
  // and a 54-mm liquid-hydrogen target.  LH2 contains one mole of protons per
  // mole of hydrogen atoms, hence no extra factor of two is needed here.
  const double nSpills = beamDays*24.0*3600.0/spill_length;
  const double incidentBeam = intensity*nSpills;
  const double beamOnTarget = incidentBeam*Rbeam;
  const double targetArealDensity =
      lh2_density*(lh2_thick/10.0)*N_A/lh2_W; // protons/cm^2
  const double integratedLuminosity = beamOnTarget*targetArealDensity; // cm^-2
  const double producedYield =
      integratedLuminosity*kSigmaEtaPiUb*kUbToCm2;
  const double visibleYield = producedYield*kBrEtaTo3Pi;

  const int nBins = 130;
  const double mLo = 0.68;
  const double mHi = 1.20;
  TH1D hGenerated("h_generated_true",
      "Generated a_{0}^{+}#rightarrow#eta#pi^{+};true M_{#eta#pi} [GeV/c^{2}];MC events",nBins,mLo,mHi);
  TH1D hAccepted("h_accepted_true",
      "Accepted events;true M_{#eta#pi} [GeV/c^{2}];MC events",nBins,mLo,mHi);
  TH1D hAcceptance("h_acceptance",
      "Forward-proton acceptance;true M_{#eta#pi} [GeV/c^{2}];acceptance",nBins,mLo,mHi);
  TH1D hExpectedTruth("h_expected_truth",
      "One-run expected spectrum;true M_{#eta#pi} [GeV/c^{2}];events / 4 MeV",nBins,mLo,mHi);
  TH1D hRecoAccepted("h_reco_accepted",
      "Accepted reconstructed spectrum;reconstructed M_{#eta#pi} [GeV/c^{2}];events / 4 MeV",nBins,mLo,mHi);
  TH1D hRecoAll("h_reco_all",
      "Resolution-smeared spectrum before acceptance;reconstructed M_{#eta#pi} [GeV/c^{2}];events / 4 MeV",nBins,mLo,mHi);
  TH1D hCorrected("h_acceptance_corrected",
      "Bin-by-bin acceptance-corrected spectrum;reconstructed M_{#eta#pi} [GeV/c^{2}];events / 4 MeV",nBins,mLo,mHi);

  Long64_t nAccepted = 0;
  for (Long64_t i=0;i<nEvents;++i) {
    const double mass = massPdf->GetRandom(&rng);
    TLorentzVector a0, proton;
    TwoBodyProduction(initial,mass,rng,a0,proton);
    const double theta = proton.Theta()*TMath::RadToDeg();
    const bool accepted = proton.P()>kProtonPMin &&
                          theta>kProtonThetaMin && theta<kProtonThetaMax;
    const double recoMass = rng.Gaus(mass,massResolution);
    hGenerated.Fill(mass);
    hRecoAll.Fill(recoMass);
    if (accepted) {
      ++nAccepted;
      hAccepted.Fill(mass);
      hRecoAccepted.Fill(recoMass);
    }
  }

  hAcceptance.Divide(&hAccepted,&hGenerated,1.0,1.0,"B");
  hAcceptance.SetMinimum(0.0);
  hAcceptance.SetMaximum(1.05);
  const double totalAcceptance = double(nAccepted)/double(nEvents);
  const double acceptanceError =
      std::sqrt(totalAcceptance*(1.0-totalAcceptance)/double(nEvents));
  const double acceptedYield = visibleYield*eff_acc*totalAcceptance;

  // Convert MC counts to the expected number of eta->3pi events for this run.
  hExpectedTruth.Scale(0.0);
  hExpectedTruth.Add(&hGenerated,visibleYield*eff_acc/double(nEvents));
  hRecoAll.Scale(visibleYield*eff_acc/double(nEvents));
  hRecoAccepted.Scale(visibleYield*eff_acc/double(nEvents));

  // Correct each reconstructed bin with acceptance evaluated in the matching
  // true-mass bin. Empty/zero-efficiency bins remain zero.
  for (int ib=1;ib<=nBins;++ib) {
    const double acc = hAcceptance.GetBinContent(ib);
    if (acc <= 0.0) continue;
    hCorrected.SetBinContent(ib,hRecoAccepted.GetBinContent(ib)/acc);
    const double yErr = hRecoAccepted.GetBinError(ib);
    const double aErr = hAcceptance.GetBinError(ib);
    const double y = hRecoAccepted.GetBinContent(ib);
    hCorrected.SetBinError(ib,std::sqrt(std::pow(yErr/acc,2)+
        std::pow(y*aErr/(acc*acc),2)));
  }

  auto out = std::make_unique<TFile>("a0_etapi_yield.root","RECREATE");
  massPdf->Write("h_flatte_pdf");
  hGenerated.Write(); hAccepted.Write(); hAcceptance.Write();
  hExpectedTruth.Write(); hRecoAll.Write(); hRecoAccepted.Write(); hCorrected.Write();
  TParameter<double>("beam_days",beamDays).Write();
  TParameter<double>("beam_momentum_GeV_c",pBeam).Write();
  TParameter<double>("beam_particles_per_spill",intensity).Write();
  TParameter<double>("beam_profile_fraction_Rbeam",Rbeam).Write();
  TParameter<double>("target_areal_density_protons_cm2",targetArealDensity).Write();
  TParameter<double>("integrated_luminosity_cm-2",integratedLuminosity).Write();
  TParameter<double>("cross_section_a0_etapi_ub",kSigmaEtaPiUb).Write();
  TParameter<double>("BR_eta_to_pippimpi0",kBrEtaTo3Pi).Write();
  TParameter<double>("mass_resolution_sigma_GeV",massResolution).Write();
  TParameter<double>("proton_acceptance",totalAcceptance).Write();
  TParameter<double>("proton_acceptance_error",acceptanceError).Write();
  TParameter<double>("yield_produced_a0_etapi",producedYield).Write();
  TParameter<double>("yield_visible_eta_to_3pi",visibleYield).Write();
  TParameter<double>("yield_after_acceptance",acceptedYield).Write();

  TCanvas c("c","a0 eta pi yield",1000,800);
  c.Print("a0_etapi_yield_summary.pdf[");
  hAcceptance.Draw("E1");
  TLine line(mLo,totalAcceptance,mHi,totalAcceptance);
  line.SetLineStyle(2); line.SetLineColor(kRed+1); line.Draw();
  c.Print("a0_etapi_yield_summary.pdf");

  c.Clear();
  hExpectedTruth.SetLineColor(kBlack); hExpectedTruth.SetLineWidth(2);
  hRecoAll.SetLineColor(kBlue+1); hRecoAll.SetLineWidth(2);
  hExpectedTruth.Draw("hist"); hRecoAll.Draw("hist same");
  auto leg1 = new TLegend(0.56,0.72,0.88,0.88);
  leg1->SetBorderSize(0);
  leg1->AddEntry(&hExpectedTruth,"generated truth","l");
  leg1->AddEntry(&hRecoAll,Form("smeared (#sigma=%.1f MeV)",1000.*massResolution),"l");
  leg1->Draw();
  c.Print("a0_etapi_yield_summary.pdf");

  c.Clear();
  hRecoAccepted.SetLineColor(kRed+1); hRecoAccepted.SetLineWidth(2);
  hCorrected.SetLineColor(kBlue+1); hCorrected.SetLineWidth(2);
  const double ymax = 1.25*std::max(hCorrected.GetMaximum(),hExpectedTruth.GetMaximum());
  hExpectedTruth.SetMaximum(ymax);
  hExpectedTruth.Draw("hist"); hRecoAccepted.Draw("E1 same"); hCorrected.Draw("E1 same");
  auto leg2 = new TLegend(0.51,0.67,0.88,0.88);
  leg2->SetBorderSize(0);
  leg2->AddEntry(&hExpectedTruth,"generated truth","l");
  leg2->AddEntry(&hRecoAccepted,"accepted + smeared","lep");
  leg2->AddEntry(&hCorrected,"acceptance corrected","lep");
  leg2->Draw();
  c.Print("a0_etapi_yield_summary.pdf");

  c.Clear();
  TLatex text; text.SetNDC(); text.SetTextSize(0.035);
  text.DrawLatex(0.10,0.88,"#pi^{+}p #rightarrow a_{0}^{+}p, a_{0}^{+}#rightarrow#eta#pi^{+}");
  text.DrawLatex(0.10,0.80,Form("Run: %.3g day, p_{beam}=%.3g GeV/c",beamDays,pBeam));
  text.DrawLatex(0.10,0.72,Form("N_{beam on target}=%.4g",beamOnTarget));
  text.DrawLatex(0.10,0.64,Form("L_{int}=%.4g cm^{-2}",integratedLuminosity));
  text.DrawLatex(0.10,0.56,Form("Produced a_{0}#rightarrow#eta#pi: %.4g",producedYield));
  text.DrawLatex(0.10,0.48,Form("Visible (#eta#rightarrow#pi^{+}#pi^{-}#pi^{0}): %.4g",visibleYield));
  text.DrawLatex(0.10,0.40,Form("Proton acceptance: %.4f #pm %.4f",totalAcceptance,acceptanceError));
  text.DrawLatex(0.10,0.32,Form("Expected after acceptance: %.4g",acceptedYield));
  text.DrawLatex(0.10,0.24,Form("Mass resolution #sigma: %.2f MeV/c^{2}",1000.*massResolution));
  c.Print("a0_etapi_yield_summary.pdf");
  c.Print("a0_etapi_yield_summary.pdf]");

  out->Write();
  out->Close();

  std::cout << "\n=== a0 -> eta pi yield estimate ===\n"
            << "beam days                  : " << beamDays << '\n'
            << "beam on target             : " << beamOnTarget << '\n'
            << "target areal density [cm-2]: " << targetArealDensity << '\n'
            << "integrated luminosity [cm-2]: " << integratedLuminosity << '\n'
            << "produced a0->eta pi        : " << producedYield << '\n'
            << "visible eta->3pi           : " << visibleYield << '\n'
            << "proton acceptance          : " << totalAcceptance
            << " +/- " << acceptanceError << '\n'
            << "yield after acceptance     : " << acceptedYield << '\n'
            << "Outputs: a0_etapi_yield.root, a0_etapi_yield_summary.pdf\n";
}
