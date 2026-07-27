// One-event TPC display for
//   pi+ p -> a0+ p, a0+ -> eta pi+, eta -> pi+ pi- pi0
//
// Run from phase-space/:
//   root -l 'a0_tpc_event_display.C(12345,1.8)'
//
// Arguments are random seed and beam momentum [GeV/c].  B = 0.

#include "../../tpc-calib/TPCEventDisplayHelper.hh"
#include "../../tpc-calib/pid/Bethe_P10.cc"

#include <TArrow.h>
#include <TCanvas.h>
#include <TColor.h>
#include <TEllipse.h>
#include <TGenPhaseSpace.h>
#include <TH1D.h>
#include <TLegend.h>
#include <TLatex.h>
#include <TLine.h>
#include <TLorentzVector.h>
#include <TMarker.h>
#include <TPolyLine.h>
#include <TRandom3.h>
#include <TStyle.h>
#include <TSystem.h>
#include <TVector3.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace A0TPCDisplay {

constexpr double kTargetZ = +143.0; // mm (opposite side from the E72 helper default)
constexpr double kOriginalTargetZ = -143.0;
constexpr double kMpi     = 0.13957039;
constexpr double kMpi0    = 0.1349768;
constexpr double kMp      = 0.938272088;
constexpr double kMeta    = 0.547862;
constexpr double kMa0     = 0.980;
constexpr double kGEtaPi  = 0.324;
constexpr double kGKK     = 0.329;
constexpr double kMKch    = 0.493677;
constexpr double kMK0     = 0.497611;
constexpr double kKsCtauMm = 26.844;
constexpr double kTPCOuterRadius = 390.75; // outer edge of layer 31 [mm]
constexpr double kHolderRadius = 40.0;      // 80 mm diameter [mm]
constexpr double kDiffusion = 0.71;         // transverse diffusion [mm/sqrt(cm)]
//constexpr double kDiffusion = 0.3;         // transverse diffusion [mm/sqrt(cm)]
constexpr double kDriftDistance = 40.0;     // assumed drift distance [cm]
constexpr int kDiffusionSamples = 40;

struct Particle {
  const char *name;
  TLorentzVector p4;
  int charge;
  Color_t color;
  Style_t style;
};

// Rotate only the original TPC geometry by 180 degrees about (Z,X)=(0,0):
// (Z,X) -> (-Z,-X).  The beam/reaction coordinates are left unchanged.
TH2Poly *MakeRotatedTPCPadMap(const char *name, const char *title)
{
  auto h = new TH2Poly(name, title, -250.0, 250.0, -250.0, 250.0);
  h->GetXaxis()->SetTitle("Z [mm]");
  h->GetYaxis()->SetTitle("X [mm]");
  Double_t z[5], x[5];

  for (Int_t layer = 0; layer < NumOfLayersTPC; ++layer) {
    const double length = tpc::padParameter[layer][5];
    const double startDeg = 180.0 - (360.0/tpc::padParameter[layer][3])
                                     *tpc::padParameter[layer][1]/2.0;
    const double start = (-1.0 + startDeg/180.0)*TMath::Pi();
    const double delta = (360.0/tpc::padParameter[layer][3])/180.0*TMath::Pi();
    const double radius = tpc::padParameter[layer][2];
    const int nPads = tpc::padParameter[layer][1];

    for (Int_t pad = 0; pad < nPads; ++pad) {
      const double a0 = pad*delta + start;
      const double a1 = (pad + 1)*delta + start;
      const double localZ[4] = {
        (radius - length/2.0)*std::cos(a0),
        (radius + length/2.0)*std::cos(a0),
        (radius + length/2.0)*std::cos(a1),
        (radius - length/2.0)*std::cos(a1)
      };
      const double localX[4] = {
        (radius - length/2.0)*std::sin(a0),
        (radius + length/2.0)*std::sin(a0),
        (radius + length/2.0)*std::sin(a1),
        (radius - length/2.0)*std::sin(a1)
      };
      for (int corner = 0; corner < 4; ++corner) {
        z[corner] = -(localZ[corner] + kOriginalTargetZ);
        x[corner] = -localX[corner];
      }
      z[4] = z[0];
      x[4] = x[0];
      h->AddBin(5, z, x);
    }
  }
  return h;
}

double Kallen(double x, double y, double z)
{
  return std::sqrt(std::max(0.0, x*x + y*y + z*z - 2*x*y - 2*x*z - 2*y*z));
}

double TwoBodyPCM(double m, double m1, double m2)
{
  return (m > m1 + m2) ? Kallen(m*m, m1*m1, m2*m2)/(2.0*m) : 0.0;
}

std::complex<double> Rho(double m, double m1, double m2)
{
  const double a = 1.0 - std::pow((m1 + m2)/m, 2);
  const double b = 1.0 - std::pow((m1 - m2)/m, 2);
  return std::sqrt(std::complex<double>(a*b, 0.0));
}

double FlatteDensity(double m, double sqrtS, bool kkChannel)
{
  const double threshold = kkChannel ? kMKch + kMK0 : kMeta + kMpi;
  if (m <= threshold || m >= sqrtS - kMp) return 0.0;
  const auto rhoEtaPi = Rho(m, kMeta, kMpi);
  const auto rhoKK = 0.5*(Rho(m, kMKch, kMKch) + Rho(m, kMKch, kMK0));
  const std::complex<double> den(kMa0*kMa0 - m*m, 0.0);
  const auto amp = 1.0/(den - std::complex<double>(0.0, 1.0)
                            *(kGEtaPi*rhoEtaPi + kGKK*rhoKK));
  const double observedRho = kkChannel
      ? std::max(0.0, Rho(m, kMKch, kMK0).real())
      : std::max(0.0, rhoEtaPi.real());
  return TwoBodyPCM(sqrtS, m, kMp)*std::norm(amp)*observedRho;
}

TLorentzVector TwoBodyDecay(const TLorentzVector &parent, double m1, double m2,
                            TRandom3 &rng, TLorentzVector &daughter2)
{
  const double p = TwoBodyPCM(parent.M(), m1, m2);
  const double c = rng.Uniform(-1.0, 1.0);
  const double s = std::sqrt(std::max(0.0, 1.0 - c*c));
  const double phi = rng.Uniform(0.0, 2.0*TMath::Pi());
  const TVector3 v(p*s*std::cos(phi), p*s*std::sin(phi), p*c);
  TLorentzVector d1(v, std::sqrt(p*p + m1*m1));
  daughter2.SetPxPyPzE(-v.X(), -v.Y(), -v.Z(), std::sqrt(p*p + m2*m2));
  d1.Boost(parent.BoostVector());
  daughter2.Boost(parent.BoostVector());
  return d1;
}

bool GenerateUnweighted(TGenPhaseSpace &gen, TRandom3 &rng)
{
  const double wmax = gen.GetWtMax();
  for (int i = 0; i < 100000 && wmax > 0.0; ++i) {
    const double w = gen.Generate();
    if (rng.Uniform(0.0, wmax) <= w) return true;
  }
  return false;
}

// Straight propagation at B=0. Energy loss and multiple scattering are omitted.
TPolyLine *MakeTrack(const Particle &particle, const TVector3 &start,
                     double stepMm = 1.0)
{
  std::vector<double> z{ start.Z() };
  std::vector<double> x{ start.X() };
  TVector3 pos = start; // (x,y,z) [mm]
  TVector3 mom = particle.p4.Vect(); // [GeV/c]

  for (int i = 0; i < 2500; ++i) {
    const TVector3 dir = mom.Unit();
    pos += stepMm*dir;

    if (pos.Z() <= -250.0 || pos.Z() >= 250.0 ||
        pos.X() <= -250.0 || pos.X() >= 250.0) break;
    z.push_back(pos.Z());
    x.push_back(pos.X());
    const double radius = std::hypot(pos.Z() - kTargetZ, pos.X());
    if (radius > kTPCOuterRadius || std::abs(pos.Y()) > 300.0) break;
  }

  auto line = new TPolyLine(static_cast<int>(z.size()), z.data(), x.data());
  line->SetLineColor(particle.color);
  line->SetLineStyle(particle.style);
  line->SetLineWidth(3);
  return line;
}

// Accumulate mean Bethe-Bloch energy loss in the crossed TH2Poly pads.
// direction=+1 traces an outgoing track; direction=-1 traces the incoming beam
// backward from the reaction vertex toward -z.
void AccumulatePadEnergy(TH2Poly *padMap, const Particle &particle,
                         TRandom3 &rng, const TVector3 &start,
                         int direction = +1, double stepMm = 1.0)
{
  TVector3 pos = start;
  const TVector3 dir = direction*particle.p4.Vect().Unit();
  const double massMeV = 1000.0*particle.p4.M();
  const double beta = particle.p4.Beta();
  const double dedxKeVPerCm = Caldedx(massMeV, beta);
  const double stepEnergyKeV = dedxKeVPerCm*(stepMm/10.0);
  const double sigmaMm = kDiffusion*std::sqrt(kDriftDistance);

  for (int i = 0; i < 2500; ++i) {
    pos += stepMm*dir;
    const double radius = std::hypot(pos.Z() - kTargetZ, pos.X());
    if (radius > kTPCOuterRadius || std::abs(pos.Y()) > 300.0) break;
    if (radius < kHolderRadius) continue;
    // Split the charge into Gaussian samples to approximate transverse diffusion
    // during a 40 cm drift. Both displayed pad-plane coordinates are smeared.
    for (int sample = 0; sample < kDiffusionSamples; ++sample) {
      const double zDiffused = pos.Z() + rng.Gaus(0.0, sigmaMm);
      const double xDiffused = pos.X() + rng.Gaus(0.0, sigmaMm);
      const int bin = padMap->FindBin(zDiffused, xDiffused);
      if (bin > 0) {
        padMap->SetBinContent(bin, padMap->GetBinContent(bin)
                                  + stepEnergyKeV/kDiffusionSamples);
      }
    }
  }
}

} // namespace A0TPCDisplay

void DrawA0TPCChannel(bool kkChannel, UInt_t seed, double pBeam,
                      bool drawTracks)
{
  using namespace A0TPCDisplay;
  TRandom3 rng(seed);
  const TVector3 primaryVertex(0.0, 0.0, kTargetZ);

  const TLorentzVector beam(0, 0, pBeam, std::sqrt(pBeam*pBeam + kMpi*kMpi));
  const TLorentzVector target(0, 0, 0, kMp);
  const TLorentzVector initial = beam + target;
  const double sqrtS = initial.M();

  const char *tag = kkChannel ? "kk" : "etapi";
  const double threshold = kkChannel ? kMKch + kMK0 : kMeta + kMpi;
  std::unique_ptr<TH1D> massPdf(new TH1D(Form("h_a0_mass_%s", tag), "", 3000,
                                         threshold, sqrtS - kMp));
  massPdf->SetDirectory(nullptr);
  for (int bin = 1; bin <= massPdf->GetNbinsX(); ++bin) {
    const double m = massPdf->GetBinCenter(bin);
    massPdf->SetBinContent(bin, FlatteDensity(m, sqrtS, kkChannel));
  }

  const double sampledMass = massPdf->GetRandom(&rng);
  TLorentzVector proton;
  const TLorentzVector a0 = TwoBodyDecay(initial, sampledMass, kMp, rng, proton);
  const Color_t brightProton = TColor::GetColor("#FF6D00");
  const Color_t brightBachelorPi = TColor::GetColor("#FF1744");
  const Color_t brightDecayPiPlus = TColor::GetColor("#F500FF");
  const Color_t brightDecayPiMinus = TColor::GetColor("#76FF03");
  const Color_t brightKaon = TColor::GetColor("#FF1744");
  std::vector<Particle> primaryParticles = {
    {"p", proton, +1, brightProton, 1}
  };
  std::vector<Particle> displacedParticles;
  TVector3 decayVertex = primaryVertex;
  double ksFlightMm = 0.0;

  if (!kkChannel) {
    TLorentzVector bachelorPi;
    TLorentzVector eta = TwoBodyDecay(a0, kMeta, kMpi, rng, bachelorPi);
    TGenPhaseSpace etaDecay;
    double etaMasses[3] = {kMpi, kMpi, kMpi0};
    if (!etaDecay.SetDecay(eta, 3, etaMasses) || !GenerateUnweighted(etaDecay, rng)) {
      std::cerr << "Failed to generate eta -> pi+ pi- pi0 decay\n";
      return;
    }
    primaryParticles.push_back({"#pi^{+} (a_{0})", bachelorPi, +1, brightBachelorPi, 1});
    primaryParticles.push_back({"#pi^{+} (#eta)", *etaDecay.GetDecay(0), +1, brightDecayPiPlus, 1});
    primaryParticles.push_back({"#pi^{-} (#eta)", *etaDecay.GetDecay(1), -1, brightDecayPiMinus, 1});
  } else {
    TLorentzVector k0bar;
    const TLorentzVector kPlus = TwoBodyDecay(a0, kMKch, kMK0, rng, k0bar);
    TLorentzVector ksPiMinus;
    const TLorentzVector ksPiPlus = TwoBodyDecay(k0bar, kMpi, kMpi, rng, ksPiMinus);
    ksFlightMm = rng.Exp((k0bar.P()/k0bar.M())*kKsCtauMm);
    decayVertex += ksFlightMm*k0bar.Vect().Unit();
    primaryParticles.push_back({"K^{+} (a_{0})", kPlus, +1, brightKaon, 1});
    displacedParticles.push_back({"#pi^{+} (K_{S}^{0})", ksPiPlus, +1, brightDecayPiPlus, 1});
    displacedParticles.push_back({"#pi^{-} (K_{S}^{0})", ksPiMinus, -1, brightDecayPiMinus, 1});
  }
  const Particle incidentBeam = {
    "incident #pi^{+}", beam, +1, kBlack, 2
  };

  gStyle->SetOptStat(0);
  auto canvas = new TCanvas(Form("c_a0_tpc_%s", tag),
                            Form("a0+ TPC event: %s", tag), 900, 850);
  canvas->SetRightMargin(0.18);
  canvas->SetLeftMargin(0.15);
  canvas->SetGrid(0, 0);

  auto padMap = MakeRotatedTPCPadMap(Form("h_a0_tpc_%s", tag),
      ";Z [mm];X [mm]");
  AccumulatePadEnergy(padMap, incidentBeam, rng, primaryVertex, -1);
  for (const auto &particle : primaryParticles)
    AccumulatePadEnergy(padMap, particle, rng, primaryVertex);
  for (const auto &particle : displacedParticles)
    AccumulatePadEnergy(padMap, particle, rng, decayVertex);

  gStyle->SetPalette(kBird);
  padMap->SetLineWidth(0);
  padMap->SetMinimum(0.0);
  padMap->SetMaximum(1.10*padMap->GetMaximum());
  padMap->GetZaxis()->SetTitle("mean deposited energy [keV/pad]");
  padMap->Draw("COLZ");
  padMap->GetXaxis()->SetLimits(-250.0, 250.0);
  padMap->GetYaxis()->SetRangeUser(-250.0, 250.0);
  padMap->GetXaxis()->SetNdivisions(505);
  padMap->GetYaxis()->SetNdivisions(505);

  const Color_t fluorescentPink = TColor::GetColor("#FF2D95");
  const Color_t fluorescentMint = TColor::GetColor("#00FFB3");
  tpcdisp::DrawTarget(kTargetZ, 27.0, fluorescentPink, 1, 4);
  tpcdisp::DrawTargetHolder(kTargetZ, kHolderRadius, fluorescentMint, 1, 4);

  if (drawTracks) {
    for (const auto &particle : primaryParticles)
      MakeTrack(particle, primaryVertex)->Draw("L same");
    for (const auto &particle : displacedParticles)
      MakeTrack(particle, decayVertex)->Draw("L same");

    // Beam trajectory without an arrowhead, ending at the holder boundary.
    auto beamLine = new TLine(-249.0, 0.0, kTargetZ - kHolderRadius, 0.0);
    beamLine->SetLineColor(kBlack);
    beamLine->SetLineStyle(1);
    beamLine->SetLineWidth(2);
    beamLine->Draw("same");
  }

  auto vertexOutline = new TMarker(kTargetZ, 0.0, 29);
  vertexOutline->SetMarkerColor(kBlack);
  vertexOutline->SetMarkerSize(2.4);
  vertexOutline->Draw("same");
  auto vertex = new TMarker(kTargetZ, 0.0, 29);
  vertex->SetMarkerColor(kYellow);
  vertex->SetMarkerSize(1.9);
  vertex->Draw("same");

  TMarker *ksVertexMarker = nullptr;
  if (kkChannel) {
    auto ksOutline = new TMarker(decayVertex.Z(), decayVertex.X(), 29);
    ksOutline->SetMarkerColor(kBlack);
    ksOutline->SetMarkerSize(2.2);
    ksOutline->Draw("same");
    ksVertexMarker = new TMarker(decayVertex.Z(), decayVertex.X(), 29);
    ksVertexMarker->SetMarkerColor(kYellow);
    ksVertexMarker->SetMarkerSize(1.7);
    ksVertexMarker->Draw("same");
  }

  canvas->Modified();
  canvas->Update();
  canvas->SaveAs(Form("a0_tpc_event_display_%s.pdf", tag));
  canvas->SaveAs(Form("a0_tpc_event_display_%s.png", tag));

  std::cout << "Generated " << tag << " event at z_target = " << kTargetZ << " mm\n"
            << "  sqrt(s) = " << sqrtS << " GeV, M(a0) = " << sampledMass << " GeV/c^2\n"
            << "  saved a0_tpc_event_display_" << tag << ".pdf and .png\n";
}

void a0_tpc_event_display_loop(UInt_t firstSeed = 12342, double pBeam = 1.8,
                               Bool_t drawTracks = kTRUE);

void a0_tpc_event_display(UInt_t seed = 12342, double pBeam = 1.8,
                          Bool_t drawTracks = kTRUE,
                          Bool_t interactive = kTRUE)
{
  if (interactive) {
    a0_tpc_event_display_loop(seed, pBeam, drawTracks);
    return;
  }
  DrawA0TPCChannel(false, seed, pBeam, drawTracks);
  DrawA0TPCChannel(true, seed + 1, pBeam, drawTracks);
}

void a0_tpc_event_display_loop(UInt_t firstSeed, double pBeam,
                               Bool_t drawTracks)
{
  UInt_t seed = firstSeed;
  std::string input;

  while (true) {
    DrawA0TPCChannel(false, seed, pBeam, drawTracks);
    DrawA0TPCChannel(true, seed + 1, pBeam, drawTracks);
    gSystem->ProcessEvents();

    std::cout << "\nShowing eta-pi seed " << seed
              << " and KK seed " << seed + 1 << "\n"
              << "Press Enter for next events, or type q then Enter to quit: "
              << std::flush;
    if (!std::getline(std::cin, input) || input == "q" || input == "Q") break;
    seed += 2;
  }
}
