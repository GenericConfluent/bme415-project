{
  description = "Nanopore signal simulation tools for the project";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};

      squigulator = pkgs.stdenv.mkDerivation rec {
        pname = "squigulator";
        version = "0.5.0";
        src = pkgs.fetchFromGitHub {
          owner = "hasindu2008";
          repo = "squigulator";
          rev = "v${version}";
          hash = "sha256-zoWhHewgnWeLckj8HREd3InA/+kfz6WBxSu0mZqvY30=";
          fetchSubmodules = true;
        };
        buildInputs = [ pkgs.zlib ];
        enableParallelBuilding = true;
        installPhase = ''
          install -Dm755 squigulator $out/bin/squigulator
        '';
      };
    in
    {
      packages.${system} = {
        inherit squigulator;
        default = squigulator;
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ squigulator pkgs.tinymist ];
      };
    };
}
