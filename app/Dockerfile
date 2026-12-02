# --- build stage ---
FROM mcr.microsoft.com/dotnet/sdk:11.0 AS build
WORKDIR /src

COPY KumoExample.csproj .
RUN dotnet restore

COPY Program.cs .
RUN dotnet publish -c Release -o /app/publish --no-restore

# --- runtime stage ---
FROM mcr.microsoft.com/dotnet/runtime:11.0 AS final
WORKDIR /app
COPY --from=build /app/publish .

ENTRYPOINT ["dotnet", "KumoExample.dll"]